//! Kernels for iteration shapes, around element functions translated from
//! the program.

use std::collections::HashSet;

use crate::{
    builder::Builder, layout::Layout, rvalue_operands, BinOp, BlockId, Const, Function, Invalid, Kernel,
    Local, Operand, Rvalue, Special, Statement, Terminator, Ty,
};

/// Can the first stage of a map start with zeroed outputs? The first
/// parameters are the old values, one per result. Translation copies them
/// into mutable locals even when the loop immediately overwrites them.
/// Follow those copies until overwritten. Any other use, including a check
/// or a result left unchanged on just one path, requires the upload.
pub fn writes_only(stage: &Function) -> bool {
    let blocks = &stage.kernel.blocks;
    let mut incoming = vec![HashSet::new(); blocks.len()];
    incoming[0].extend((0..stage.results.len() as u32).map(Local));
    let mut pending = vec![BlockId(0)];
    while let Some(id) = pending.pop() {
        let block = &blocks[id.0 as usize];
        let mut old = incoming[id.0 as usize].clone();
        for statement in &block.statements {
            let Statement::Assign(dest, value) = statement else {
                // A store through a pointer is outside this proof.
                return false;
            };
            if matches!(value, Rvalue::Use(Operand::Local(src)) if old.contains(src)) {
                old.insert(*dest);
            } else {
                if rvalue_operands(value).iter().any(|op| matches!(op, Operand::Local(l) if old.contains(l))) {
                    return false;
                }
                old.remove(dest);
            }
        }
        // A join (including a loop header) needs another visit whenever
        // a new path brings in a previously unseen copy.
        let mut visit = |target: BlockId| {
            let entry = &mut incoming[target.0 as usize];
            let before = entry.len();
            entry.extend(&old);
            if entry.len() != before {
                pending.push(target);
            }
        };
        match block.terminator {
            Terminator::Goto(target) => visit(target),
            Terminator::If(condition, yes, no) => {
                if matches!(condition, Operand::Local(l) if old.contains(&l)) {
                    return false;
                }
                visit(yes);
                visit(no);
            }
            Terminator::Return if stage.results.iter().any(|l| old.contains(l)) => return false,
            Terminator::Return | Terminator::Fail => {}
        }
    }
    true
}

/// An in-place map kernel's parameters before its stages' scalars: the
/// first output slice, its length, the failure flag, a pointer per other
/// output slice and per input slice, and with `repeated` the pass count.
pub fn in_place_map_prefix(outputs: usize, inputs: usize, repeated: bool) -> Vec<Ty> {
    let mut prefix = vec![Ty::Ptr, Ty::U64, Ty::Ptr];
    prefix.extend(std::iter::repeat_n(Ty::Ptr, outputs - 1 + inputs));
    if repeated {
        prefix.push(Ty::U32);
    }
    prefix
}

/// `outputs[..][i] = stages(outputs[..][i], inputs[..][i])` for every
/// `i < len`, applying the stages in order, and with `repeated` doing all
/// of that `passes` times. Each element is independent, so passes can run
/// per element: `passes` launches over the slices and one launch looping
/// per element compute the same.
///
/// Each slice's element holds the numbers its [`Layout`] lists. Each stage
/// takes every output's numbers, in order, then every input's, then
/// scalars of its own, and returns the outputs' new numbers in the same
/// order. The inputs are read-only, and every slice holds at least `len`
/// elements. The kernel's parameters are [`in_place_map_prefix`], then
/// every stage's scalars in order. One thread handles one element, in a
/// `Grid::Linear` launch of at most `u32::MAX` threads.
///
/// Where a stage fails (`Terminator::Fail`), the thread writes 1 to the
/// `u32` failure flag and stops. Earlier stores are harmless: the CPU would
/// have panicked there, so the caller discards every result and runs the
/// original code instead.
pub fn in_place_map(
    name: &str,
    outputs: &[Layout],
    inputs: &[Layout],
    stages: &[&Function],
    repeated: bool,
) -> Result<Kernel, Invalid> {
    if outputs.is_empty() {
        return Err(Invalid("a map writes at least one slice".into()));
    }
    for layout in outputs.iter().chain(inputs) {
        layout.validate()?;
    }
    let written: Vec<Ty> = outputs.iter().flat_map(Layout::types).collect();
    let read: Vec<Ty> = inputs.iter().flat_map(Layout::types).collect();
    let taken = written.len() + read.len();
    for stage in stages {
        let params = stage.params();
        if params.get(..written.len()) != Some(&written[..]) || stage.result_types() != written {
            return Err(Invalid(format!("stage `{}` doesn't map {written:?} to new values", stage.kernel.name)));
        }
        if params.get(written.len()..taken) != Some(&read[..]) {
            return Err(Invalid(format!("stage `{}` doesn't take the inputs {read:?}", stage.kernel.name)));
        }
        if let Some(ty) = params[taken..].iter().find(|ty| !ty.is_passable()) {
            return Err(Invalid(format!("stage `{}` takes a {ty:?}, which can't be passed", stage.kernel.name)));
        }
    }
    let prefix = in_place_map_prefix(outputs.len(), inputs.len(), repeated);
    let mut types = prefix.clone();
    for stage in stages {
        types.extend_from_slice(&stage.params()[taken..]);
    }
    let (mut b, params) = Builder::new(name, &types);
    let (len, flag) = (params[1], params[2]);
    let output_pointers: Vec<Local> = std::iter::once(params[0]).chain(params[3..2 + outputs.len()].iter().copied()).collect();
    let input_pointers = &params[2 + outputs.len()..2 + outputs.len() + inputs.len()];
    let mut scalars = params[prefix.len()..].iter().copied();
    let stage_scalars: Vec<Vec<Operand>> = stages
        .iter()
        .map(|stage| (taken..stage.params().len()).map(|_| scalars.next().unwrap().into()).collect())
        .collect();

    let i = b.special(Special::X);
    let wide = b.cast(i, Ty::U64);
    let inside = b.binary(BinOp::Lt, wide, len);
    let (work, done, failed) = (b.block(), b.block(), b.block());
    b.branch(inside, work, done);

    b.switch_to(failed);
    b.store(flag, Const::int(Ty::U32, 1));
    b.ret();

    b.switch_to(work);
    // Each number's address in this thread's element, and its value.
    let addresses = |b: &mut Builder, pointers: &[Local], layouts: &[Layout]| -> Vec<(Local, Local)> {
        let mut numbers = Vec::new();
        for (&pointer, layout) in pointers.iter().zip(layouts) {
            let element = b.assign(Rvalue::Offset(pointer.into(), wide.into(), layout.size));
            for &(offset, ty) in &layout.leaves {
                let address = b.assign(Rvalue::Offset(element.into(), Const::int(Ty::U64, offset.into()).into(), 1));
                let value = b.load(address, ty);
                numbers.push((address, value));
            }
        }
        numbers
    };
    let values = addresses(&mut b, &output_pointers, outputs);
    let input_values: Vec<Operand> =
        addresses(&mut b, input_pointers, inputs).into_iter().map(|(_, value)| value.into()).collect();
    let apply = |b: &mut Builder| {
        for (stage, scalars) in stages.iter().zip(&stage_scalars) {
            let mut args: Vec<Operand> = values.iter().map(|&(_, value)| value.into()).collect();
            args.extend_from_slice(&input_values);
            args.extend_from_slice(scalars);
            let results = b.inline(stage, &args, Some(failed));
            for (&(_, value), result) in values.iter().zip(results) {
                b.set(value, Rvalue::Use(result.into()));
            }
        }
    };
    if repeated {
        let passes = params[prefix.len() - 1];
        let pass = b.copy(Const::int(Ty::U32, 0));
        let (head, body, exit) = (b.block(), b.block(), b.block());
        b.goto(head);
        b.switch_to(head);
        let more = b.binary(BinOp::Lt, pass, passes);
        b.branch(more, body, exit);
        b.switch_to(body);
        apply(&mut b);
        b.set(pass, Rvalue::Binary(BinOp::Add, pass.into(), Const::int(Ty::U32, 1).into()));
        b.goto(head);
        b.switch_to(exit);
    } else {
        apply(&mut b);
    }
    for &(address, value) in &values {
        b.store(address, value);
    }
    b.goto(done);
    b.switch_to(done);
    b.ret();
    b.finish()
}

/// A PTX entry name for a Rust path: `a::b` becomes `a__b`.
pub fn entry_name(path: &str) -> String {
    path.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect()
}
