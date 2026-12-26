//! Body replacement (M1 question 4), runtime linkage (question 5), and the
//! kernels the rewritten bodies run.
//!
//! Functions are chosen by the recognizer (`analyze`, with
//! `CUPRITE_AUTO=1`), which also translates what they compute, or by hand:
//! `CUPRITE_REPLACE` names functions to rewrite and the multiply-add map
//! each computes, for shapes the recognizer does not handle:
//!
//! ```text
//! CUPRITE_REPLACE=cuprite_probes::transform=3,7,1;cuprite_probes::repeat=3,7,arg2
//! ```
//!
//! Each entry is `<crate>::<path>=<mul>,<add>,<passes>`, where `<passes>` is
//! a constant or `argN`, the function's N-th parameter (1-based). The named
//! function must take `&mut [u32]` first and return `()`.
//!
//! Either way, the driver builds an in-place map kernel
//! (`cuprite_kernel::shapes::in_place_map`), compiles it to PTX through
//! LLVM, and embeds its description in the rewritten body, which first
//! calls `cuprite_runtime::map_slice(values, description, &[scalars...])`.
//! If that returns 0, the GPU did the work and the function returns.
//! Otherwise the CPU loop runs and then passes what
//! `map_slice` returned to `cuprite_runtime::finished`, which lets the
//! runtime time it. The driver loads the runtime crate itself
//! (`--extern force:`), so the rewritten crate never declares it.
//! A leading call that initializes a table runs before dispatch on both paths.

use std::sync::OnceLock;

use cuprite_kernel::{
    builder::Builder, description::Description, layout::Layout, llvm::Llvm, ptx, shapes, BinOp as KBinOp, Const,
    Function, Kernel, Ty as KTy,
};
use rustc_abi::FieldIdx;
use rustc_hir::def::DefKind;
use rustc_middle::{
    mir::{
        interpret::{Scalar, CTFE_ALLOC_SALT},
        AggregateKind, BasicBlockData, Body, BorrowKind, CallSource, CastKind, CoercionSource, ConstOperand,
        ConstValue, Local, LocalDecl, ProjectionElem, RawPtrKind, UnOp,
        Operand, Place, Rvalue, SourceInfo, Statement, StatementKind, Terminator, TerminatorKind, UnwindAction,
        START_BLOCK,
    },
    ty::{self, adjustment::PointerCoercion, Ty, TyCtxt},
};
use rustc_span::{
    def_id::{DefId, LocalDefId, LOCAL_CRATE},
    Span, Spanned,
};

use crate::{
    analyze::{self, RangeEnd, Verdict},
    translate::{self, Feature, Leaf, Slice, Table},
};

pub(crate) const VAR: &str = "CUPRITE_REPLACE";
pub(crate) const RUNTIME_VAR: &str = "CUPRITE_RUNTIME";
pub(crate) const RUNTIME_DEPS_VAR: &str = "CUPRITE_RUNTIME_DEPS";
pub(crate) const RUNTIME_CRATE: &str = "cuprite_runtime";
const ENTRY: &str = "map_slice";
const FINISHED: &str = "finished";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Passes {
    Const(u32),
    /// A parameter, numbered from 1 like MIR's argument locals.
    Arg(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Replacement {
    pub(crate) path: String,
    pub(crate) mul: u32,
    pub(crate) add: u32,
    pub(crate) passes: Passes,
}

pub(crate) fn parse(spec: &str) -> Result<Vec<Replacement>, String> {
    spec.split(';')
        .filter(|entry| !entry.trim().is_empty())
        .map(|entry| {
            let malformed = || format!("malformed {VAR} entry `{entry}`");
            let (path, values) = entry.trim().split_once('=').ok_or_else(malformed)?;
            let [mul, add, passes] = values.split(',').collect::<Vec<_>>()[..] else {
                return Err(malformed());
            };
            let passes = match passes.strip_prefix("arg") {
                Some(index) => match index.parse() {
                    Ok(index) if index >= 1 => Passes::Arg(index),
                    _ => return Err(malformed()),
                },
                None => Passes::Const(passes.parse().map_err(|_| malformed())?),
            };
            Ok(Replacement {
                path: path.to_owned(),
                mul: mul.parse().map_err(|_| malformed())?,
                add: add.parse().map_err(|_| malformed())?,
                passes,
            })
        })
        .collect()
}

/// What a rewritten function runs on the GPU.
struct Job {
    range: Option<RangeEnd>,
    /// The slices written, the first parameter first.
    outputs: Vec<Slice>,
    /// Applied to each element in order.
    stages: Vec<Function>,
    /// For a repeated map, how many times.
    passes: Option<Passes>,
    /// Read-only slice parameters zipped with the slice.
    inputs: Vec<Slice>,
    /// Read-only slice parameters the code indexes, and their element types.
    tables: Vec<Table>,
    /// Numbers read from the other parameters, passed as the stages'
    /// scalars.
    scalars: Vec<Leaf>,
    after_setup: bool,
}

/// `x * mul + add` over `u32`, wrapping: what a `CUPRITE_REPLACE` entry
/// declares.
fn multiply_add(path: &str, mul: u32, add: u32) -> Function {
    let (mut b, params) = Builder::new(path, &[KTy::U32]);
    let product = b.binary(KBinOp::Mul, params[0], Const::int(KTy::U32, mul.into()));
    let sum = b.binary(KBinOp::Add, product, Const::int(KTy::U32, add.into()));
    b.finish_function(Some(sum)).expect("a valid multiply-add")
}

/// Wraps rustc's own `optimized_mir`. A function named in `CUPRITE_REPLACE`
/// gets a rewritten copy; with `CUPRITE_AUTO=1`, so does every function the
/// recognizer accepted. Everything else is returned unchanged.
pub(crate) fn optimized_mir<'tcx>(tcx: TyCtxt<'tcx>, def_id: LocalDefId) -> &'tcx Body<'tcx> {
    let body = (rustc_interface::DEFAULT_QUERY_PROVIDERS
        .queries
        .optimized_mir)(tcx, def_id);
    if !matches!(tcx.def_kind(def_id), DefKind::Fn | DefKind::AssocFn) {
        return body;
    }
    let settings = crate::settings();
    let path = format!(
        "{}::{}",
        tcx.crate_name(LOCAL_CRATE),
        tcx.def_path_str(def_id)
    );
    let manual = settings.replacements.iter().find(|r| r.path == path).map(|replacement| {
        check_signature(tcx, def_id, replacement);
        Job {
            range: None,
            outputs: vec![Slice { param: Local::from_usize(1), layout: Layout::number(KTy::U32), paths: vec![Vec::new()] }],
            stages: vec![multiply_add(&path, replacement.mul, replacement.add)],
            passes: Some(replacement.passes),
            inputs: Vec::new(),
            tables: Vec::new(),
            scalars: Vec::new(),
            after_setup: false,
        }
    });
    let automatic = || {
        if !settings.auto && (settings.report.is_none() || !analyze::needs_optimized(tcx, def_id)) {
            return None;
        }
        let verdict = analyze::recognize(tcx, def_id, Some(body))?;
        if !settings.auto {
            return None;
        }
        Some(match verdict {
            Verdict::Candidate(map) => Job {
                range: map.range,
                outputs: map.outputs,
                stages: vec![map.function],
                passes: None,
                inputs: map.inputs,
                tables: map.tables,
                scalars: map.scalars,
                after_setup: map.setup_result.is_some(),
            },
            Verdict::Repeated(maps, passes) => Job {
                range: None,
                outputs: maps[0].outputs.clone(),
                stages: maps.into_iter().map(|map| map.function).collect(),
                passes: Some(passes),
                inputs: Vec::new(),
                tables: Vec::new(),
                scalars: Vec::new(),
                after_setup: false,
            },
            Verdict::Rejected(_) => return None,
        })
    };
    let Some(job) = manual.or_else(automatic) else {
        return body;
    };
    let entry = match job.range {
        Some(RangeEnd::Argument(_) | RangeEnd::Constant(_)) => "map_prefix",
        _ => ENTRY,
    };
    let [entry, finished] = [entry, FINISHED].map(|name| {
        runtime_item(tcx, name).unwrap_or_else(|| {
            tcx.dcx().fatal(format!(
                "cuprite: `{RUNTIME_CRATE}::{name}` is not loaded; set {RUNTIME_VAR}"
            ))
        })
    });
    check_runtime(tcx, entry, finished);
    let description = describe(tcx, &path, &job);
    tcx.arena
        .alloc(rewrite(tcx, body.clone(), [entry, finished], &job, &description))
}

/// The kernel for `job`, compiled, as a description for the runtime.
fn describe(tcx: TyCtxt<'_>, path: &str, job: &Job) -> String {
    let entry = shapes::entry_name(path);
    let stages: Vec<&Function> = job.stages.iter().collect();
    let outputs: Vec<Layout> = job.outputs.iter().map(|slice| slice.layout.clone()).collect();
    let inputs: Vec<Layout> = job.inputs.iter().map(|slice| slice.layout.clone()).collect();
    let kernel = shapes::in_place_map(&entry, &outputs, &inputs, &stages, job.passes.is_some())
        .unwrap_or_else(|invalid| tcx.dcx().fatal(format!("cuprite: building the kernel for `{path}`: {invalid}")));
    let mut scalars = Vec::new();
    if job.passes.is_some() {
        scalars.push(KTy::U32);
    }
    if job.range.is_some() {
        scalars.push(KTy::U64);
    }
    scalars.extend(job.scalars.iter().map(Leaf::passed));
    Description {
        function: path.to_owned(),
        entry,
        outputs,
        write_only: job.passes.is_none() && stages.first().is_some_and(|stage| shapes::writes_only(stage)),
        inputs,
        tables: job.tables.iter().map(|table| table.element).collect(),
        repeated: job.passes.is_some(),
        scalars,
        ptx: compile(tcx, path, &kernel),
    }
    .encode()
}

/// PTX for `kernel`, through the toolchain's LLVM tools, or directly if
/// they aren't installed.
fn compile(tcx: TyCtxt<'_>, path: &str, kernel: &Kernel) -> String {
    static LLVM: OnceLock<Result<Llvm, String>> = OnceLock::new();
    let llvm = LLVM.get_or_init(|| {
        Llvm::in_sysroot(tcx.sess.opts.sysroot.path(), rustc_session::config::host_tuple())
    });
    match llvm {
        Ok(llvm) => llvm.compile(kernel).unwrap_or_else(|error| {
            tcx.dcx()
                .fatal(format!("cuprite: compiling the kernel for `{path}` through LLVM: {error}"))
        }),
        Err(reason) => {
            static WARNED: OnceLock<()> = OnceLock::new();
            WARNED.get_or_init(|| {
                tcx.dcx().warn(format!(
                    "cuprite: compiling kernels directly to PTX, without LLVM's optimizations: {reason}"
                ));
            });
            ptx::emit(kernel)
        }
    }
}

fn check_signature(tcx: TyCtxt<'_>, def_id: LocalDefId, replacement: &Replacement) {
    let fail = |reason: &str| -> ! {
        tcx.dcx().span_fatal(
            tcx.def_span(def_id),
            format!("cuprite: cannot rewrite `{}`: {reason}", replacement.path),
        )
    };
    if tcx.generics_of(def_id).count() != 0 {
        fail("generic functions are not supported");
    }
    let sig = tcx.fn_sig(def_id).instantiate_identity().skip_binder();
    let inputs = sig.inputs();
    let values_ok = inputs.first().is_some_and(|ty| {
        matches!(ty.kind(), ty::Ref(_, inner, ty::Mutability::Mut)
            if matches!(inner.kind(), ty::Slice(element) if *element == tcx.types.u32))
    });
    if !values_ok {
        fail("the first parameter must be `&mut [u32]`");
    }
    if let Passes::Arg(index) = replacement.passes {
        if inputs.get(index - 1) != Some(&tcx.types.u32) {
            fail(&format!("parameter {index} must be `u32`"));
        }
    }
    if !sig.output().is_unit() {
        fail("the function must return `()`");
    }
}

/// The rewrite calls `map_slice::<T>(&mut [T], &'static str, &[u64]) -> u64`
/// and `finished(u64)`; a runtime built for another driver version must not
/// be called with the wrong signature.
fn check_runtime<'tcx>(tcx: TyCtxt<'tcx>, entry: DefId, finished: DefId) {
    let types = &tcx.types;
    let signature = |def_id: DefId| {
        let sig = tcx.fn_sig(def_id).instantiate_identity().skip_binder();
        (sig.inputs().to_vec(), sig.output())
    };
    let (inputs, output) = signature(entry);
    let reference_to = |ty: Ty<'tcx>, mutability: ty::Mutability, check: &dyn Fn(Ty<'tcx>) -> bool| {
        matches!(ty.kind(), ty::Ref(_, inner, m) if *m == mutability && check(*inner))
    };
    let entry_ok = tcx.generics_of(entry).count() == 1
        && output == types.u64
        && matches!(inputs[..], [values, description, args]
            if reference_to(values, ty::Mutability::Mut, &|t| matches!(t.kind(), ty::Slice(_)))
                && reference_to(description, ty::Mutability::Not, &|t| t.is_str())
                && reference_to(args, ty::Mutability::Not, &|t| {
                    matches!(t.kind(), ty::Slice(element) if *element == types.u64)
                }));
    let finished_ok = signature(finished) == (vec![types.u64], types.unit);
    if !(entry_ok && finished_ok) {
        tcx.dcx().fatal(format!(
            "cuprite: `{RUNTIME_CRATE}` does not match this driver; rebuild it"
        ));
    }
}

/// An item of `cuprite_runtime`, found by name among the loaded crates.
fn runtime_item(tcx: TyCtxt<'_>, name: &str) -> Option<DefId> {
    let krate = tcx
        .crates(())
        .iter()
        .copied()
        .find(|&krate| tcx.crate_name(krate).as_str() == RUNTIME_CRATE)?;
    tcx.module_children(krate.as_def_id())
        .iter()
        .find(|child| child.ident.name.as_str() == name)
        .and_then(|child| child.res.opt_def_id())
}

/// A `&'static str` constant.
fn str_constant<'tcx>(tcx: TyCtxt<'tcx>, text: &str, span: Span) -> Operand<'tcx> {
    let alloc_id = tcx.allocate_bytes_dedup(text.as_bytes(), CTFE_ALLOC_SALT);
    let value = ConstValue::Slice {
        alloc_id,
        meta: text.len() as u64,
    };
    Operand::Constant(Box::new(ConstOperand {
        span,
        user_ty: None,
        const_: rustc_middle::mir::Const::Val(value, Ty::new_static_str(tcx)),
    }))
}

/// Statements in the entry block, before the dispatch.
struct Prologue<'a, 'tcx> {
    tcx: TyCtxt<'tcx>,
    body: &'a mut Body<'tcx>,
    statements: Vec<Statement<'tcx>>,
    source_info: SourceInfo,
    /// The locals holding the host's answers to feature tests.
    features: &'a [(Feature, Local)],
}

impl<'tcx> Prologue<'_, 'tcx> {
    /// `let local: ty = rvalue;` with a new local.
    fn assign(&mut self, ty: Ty<'tcx>, rvalue: Rvalue<'tcx>) -> Local {
        let local = self.body.local_decls.push(LocalDecl::new(ty, self.body.span));
        self.statements.push(Statement::new(
            self.source_info,
            StatementKind::Assign(Box::new((Place::from(local), rvalue))),
        ));
        local
    }

    /// A parameter's bits as a `u64`.
    fn bits(&mut self, param: Local) -> Operand<'tcx> {
        let ty = self.body.local_decls[param].ty;
        self.place_bits(Place::from(param), ty)
    }

    /// The bits of the number a leaf names, through its reference and
    /// fields.
    fn leaf_bits(&mut self, leaf: &Leaf) -> Operand<'tcx> {
        let tcx = self.tcx;
        if let Some(feature) = leaf.feature {
            let &(_, answer) = self.features.iter().find(|(known, _)| *known == feature).expect("every feature has a local");
            let bits = self.assign(tcx.types.u64, Rvalue::Cast(CastKind::IntToInt, Operand::Copy(Place::from(answer)), tcx.types.u64));
            return Operand::Copy(Place::from(bits));
        }
        let (place, ty) = self.field_place(leaf.param, leaf.deref, &leaf.fields);
        self.place_bits(place, ty)
    }

    fn field_place(&self, param: Local, deref: bool, fields: &[usize]) -> (Place<'tcx>, Ty<'tcx>) {
        let tcx = self.tcx;
        let mut ty = self.body.local_decls[param].ty;
        let mut projection = Vec::new();
        if deref {
            let ty::Ref(_, inner, _) = ty.kind() else { unreachable!("a leaf through a reference") };
            ty = *inner;
            projection.push(ProjectionElem::Deref);
        }
        for &index in fields {
            let field = translate::fields_of(tcx, ty).expect("the recognizer walked these fields")[index];
            // An array's elements are indexed, the others' fields named.
            projection.push(if matches!(ty.kind(), ty::Array(..)) {
                ProjectionElem::ConstantIndex { offset: index as u64, min_length: index as u64 + 1, from_end: false }
            } else {
                ProjectionElem::Field(FieldIdx::from_usize(index), field)
            });
            ty = field;
        }
        (Place::from(param).project_deeper(&projection, tcx), ty)
    }

    /// Expose just the array field, using the same slice ABI as a table parameter.
    fn table_parts(&mut self, table: &Table) -> [Operand<'tcx>; 2] {
        let Some(path) = &table.array else { return self.slice_parts(table.param) };
        let tcx = self.tcx;
        let deref = matches!(self.body.local_decls[table.param].ty.kind(), ty::Ref(..));
        let (place, ty) = self.field_place(table.param, deref, path);
        let ty::Array(element, _) = ty.kind() else { unreachable!("a table field is an array") };
        let region = tcx.lifetimes.re_erased;
        let array = self.assign(Ty::new_imm_ref(tcx, region, ty), Rvalue::Ref(region, BorrowKind::Shared, place));
        let ty = Ty::new_imm_ref(tcx, region, Ty::new_slice(tcx, *element));
        let slice = self.assign(ty, Rvalue::Cast(
            CastKind::PointerCoercion(PointerCoercion::Unsize, CoercionSource::Implicit),
            Operand::Copy(Place::from(array)), ty,
        ));
        self.slice_parts(slice)
    }

    /// A slice's address, exposed for the runtime (writable for a `&mut`
    /// slice), and length, each as a `u64`.
    fn slice_parts(&mut self, param: Local) -> [Operand<'tcx>; 2] {
        let tcx = self.tcx;
        let ty = self.body.local_decls[param].ty;
        let ty::Ref(_, slice, _) = ty.kind() else { unreachable!("an input is a slice reference") };
        let ty::Slice(element) = slice.kind() else { unreachable!("an input is a slice reference") };
        let (u64_ty, usize_ty) = (tcx.types.u64, tcx.types.usize);
        let place = Place::from(param).project_deeper(&[ProjectionElem::Deref], tcx);
        let (raw, element_ptr_ty) = match ty.ref_mutability() {
            Some(ty::Mutability::Mut) => (
                self.assign(Ty::new_mut_ptr(tcx, *slice), Rvalue::RawPtr(RawPtrKind::Mut, place)),
                Ty::new_mut_ptr(tcx, *element),
            ),
            _ => (
                self.assign(Ty::new_imm_ptr(tcx, *slice), Rvalue::RawPtr(RawPtrKind::Const, place)),
                Ty::new_imm_ptr(tcx, *element),
            ),
        };
        let thin = self.assign(element_ptr_ty, Rvalue::Cast(CastKind::PtrToPtr, Operand::Copy(Place::from(raw)), element_ptr_ty));
        let address = self.assign(
            usize_ty,
            Rvalue::Cast(CastKind::PointerExposeProvenance, Operand::Copy(Place::from(thin)), usize_ty),
        );
        let address = self.assign(u64_ty, Rvalue::Cast(CastKind::IntToInt, Operand::Copy(Place::from(address)), u64_ty));
        let len = self.assign(usize_ty, Rvalue::UnaryOp(UnOp::PtrMetadata, Operand::Copy(Place::from(param))));
        let len = self.assign(u64_ty, Rvalue::Cast(CastKind::IntToInt, Operand::Copy(Place::from(len)), u64_ty));
        [Operand::Copy(Place::from(address)), Operand::Copy(Place::from(len))]
    }

    /// A number's bits as a `u64`: integers and `bool` extended, floats as
    /// their IEEE bits, as `map_slice` expects.
    fn place_bits(&mut self, place: Place<'tcx>, ty: Ty<'tcx>) -> Operand<'tcx> {
        let tcx = self.tcx;
        let value = Operand::Copy(place);
        let u64_ty = tcx.types.u64;
        let local = match ty.kind() {
            ty::Uint(ty::UintTy::U64) => return value,
            ty::Int(_) | ty::Uint(_) | ty::Bool => {
                self.assign(u64_ty, Rvalue::Cast(CastKind::IntToInt, value, u64_ty))
            }
            ty::Float(ty::FloatTy::F32) => {
                let bits = self.assign(tcx.types.u32, Rvalue::Cast(CastKind::Transmute, value, tcx.types.u32));
                self.assign(u64_ty, Rvalue::Cast(CastKind::IntToInt, Operand::Copy(Place::from(bits)), u64_ty))
            }
            ty::Float(ty::FloatTy::F64) => self.assign(u64_ty, Rvalue::Cast(CastKind::Transmute, value, u64_ty)),
            _ => unreachable!("the recognizer accepts only these parameter types"),
        };
        Operand::Copy(Place::from(local))
    }
}

/// Prepends a dispatch to `body`:
///
/// ```text
/// bb0:     args = [scalar bits...]; token = map_slice::<T>(copy _1, description, &args) -> check
/// check:   switchInt(token) -> [0: done, otherwise: original entry]
/// done:    return
/// ```
///
/// Dispatch replaces the original entry, or the normal successor of a host
/// setup call. The displaced block and its backedges form the CPU fallback.
/// Each original return becomes `finished(copy token) -> done`.
fn rewrite<'tcx>(
    tcx: TyCtxt<'tcx>,
    mut body: Body<'tcx>,
    [entry, finished]: [DefId; 2],
    job: &Job,
    description: &str,
) -> Body<'tcx> {
    let span = body.span;
    let source_info = SourceInfo::outermost(span);
    let element_ty = match body.local_decls[Local::from_usize(1)].ty.kind() {
        ty::Ref(_, inner, _) => match inner.kind() {
            ty::Slice(element) => *element,
            _ => unreachable!("checked: the first parameter is a slice"),
        },
        _ => unreachable!("checked: the first parameter is a slice"),
    };
    let token = body.local_decls.push(LocalDecl::new(tcx.types.u64, span));
    let unit = body.local_decls.push(LocalDecl::new(tcx.types.unit, span));

    // The host's answers to the kernel's CPU feature tests, from the same
    // test the CPU code calls, made before the dispatch.
    let features: Vec<(Feature, Local)> = job
        .scalars
        .iter()
        .filter_map(|leaf| leaf.feature)
        .map(|feature| (feature, body.local_decls.push(LocalDecl::new(tcx.types.bool, span))))
        .collect();
    // The scalar arguments, as `&[u64]`.
    let mut prologue = Prologue {
        tcx,
        body: &mut body,
        statements: Vec::new(),
        source_info,
        features: &features,
    };
    let mut bits = Vec::new();
    match job.passes {
        Some(Passes::Const(passes)) => {
            bits.push(Operand::const_from_scalar(tcx, tcx.types.u64, Scalar::from_u64(passes.into()), span));
        }
        Some(Passes::Arg(index)) => bits.push(prologue.bits(Local::from_usize(index))),
        None => {}
    }
    if let Some(end) = job.range {
        // map_prefix consumes the end; the kernel sees the original length.
        match end {
            RangeEnd::Length => {}
            RangeEnd::Argument(local) => bits.push(prologue.bits(local)),
            RangeEnd::Constant(n) => bits.push(Operand::const_from_scalar(tcx, tcx.types.u64, Scalar::from_u64(n), span)),
        }
        let output = Operand::Copy(Place::from(job.outputs[0].param));
        let len = prologue.assign(tcx.types.usize, Rvalue::UnaryOp(UnOp::PtrMetadata, output));
        bits.push(prologue.bits(len));
    }
    for leaf in &job.scalars {
        bits.push(prologue.leaf_bits(leaf));
    }
    let slices = job.outputs[1..].iter().chain(&job.inputs).map(|slice| slice.param);
    for param in slices {
        bits.extend(prologue.slice_parts(param));
    }
    for table in &job.tables {
        bits.extend(prologue.table_parts(table));
    }
    let u64_ty = tcx.types.u64;
    let array_ty = Ty::new_array(tcx, u64_ty, bits.len() as u64);
    let array = prologue.assign(
        array_ty,
        Rvalue::Aggregate(Box::new(AggregateKind::Array(u64_ty)), bits.into_iter().collect()),
    );
    let array_ref_ty = Ty::new_imm_ref(tcx, tcx.lifetimes.re_erased, array_ty);
    let array_ref = prologue.assign(
        array_ref_ty,
        Rvalue::Ref(tcx.lifetimes.re_erased, BorrowKind::Shared, Place::from(array)),
    );
    let slice_ty = Ty::new_imm_ref(tcx, tcx.lifetimes.re_erased, Ty::new_slice(tcx, u64_ty));
    let args_slice = prologue.assign(
        slice_ty,
        Rvalue::Cast(
            CastKind::PointerCoercion(PointerCoercion::Unsize, CoercionSource::Implicit),
            Operand::Copy(Place::from(array_ref)),
            slice_ty,
        ),
    );
    let statements = prologue.statements;

    let args = [
        Operand::Copy(Place::from(Local::from_usize(1))),
        str_constant(tcx, description, span),
        Operand::Copy(Place::from(args_slice)),
    ]
    .map(|node| Spanned { node, span });

    let terminator = |kind| Some(Terminator { source_info, kind });
    let call = |func: Operand<'tcx>, args: Box<[Spanned<Operand<'tcx>>]>, destination, target| {
        TerminatorKind::Call {
            func,
            args,
            destination: Place::from(destination),
            target: Some(target),
            unwind: UnwindAction::Continue,
            call_source: CallSource::Normal,
            fn_span: span,
        }
    };
    let blocks = body.basic_blocks_mut();
    // A leading host call keeps its original entry and unwind edge. Only
    // its normal return reaches dispatch. Backedges into the continuation
    // stay entirely inside the original CPU body when dispatch declines.
    let dispatch = if job.after_setup {
        let TerminatorKind::Call { target: Some(target), .. } = blocks[START_BLOCK].terminator().kind else {
            unreachable!("matched the optimized setup call")
        };
        target
    } else { START_BLOCK };
    let original = blocks.push(blocks[dispatch].clone());
    for (id, block) in blocks.iter_enumerated_mut() {
        if job.after_setup && id == START_BLOCK { continue }
        block.terminator_mut().successors_mut(|target| {
            if *target == dispatch {
                *target = original;
            }
        });
    }
    let done = blocks.push(BasicBlockData::new(
        terminator(TerminatorKind::Return),
        false,
    ));
    // The original body's returns, before the new blocks: report first.
    let token_arg = || {
        Box::new([Spanned {
            node: Operand::Copy(Place::from(token)),
            span,
        }]) as Box<[_]>
    };
    let finished_fn = || Operand::function_handle(tcx, finished, &[], span);
    for block in blocks.iter_mut().take(done.as_usize()).skip(1) {
        if let TerminatorKind::Return = block.terminator().kind {
            block.terminator_mut().kind = call(finished_fn(), token_arg(), unit, done);
        }
    }
    let check = blocks.push(BasicBlockData::new(
        terminator(TerminatorKind::if_(
            Operand::Copy(Place::from(token)),
            original,
            done,
        )),
        false,
    ));
    let entry_fn = Operand::function_handle(tcx, entry, &[element_ty.into()], span);
    let mut start = BasicBlockData::new(terminator(call(entry_fn, Box::new(args), token, check)), false);
    start.statements = statements;
    if features.is_empty() {
        blocks[dispatch] = start;
        return body;
    }
    // `answer = test(bit)` for each feature, in order, then the dispatch.
    let mut next = blocks.push(start);
    for (index, &(feature, answer)) in features.iter().enumerate().rev() {
        let bit = Operand::const_from_scalar(tcx, tcx.types.u32, Scalar::from_u32(feature.bit), span);
        let test = Operand::function_handle(tcx, feature.test, &[], span);
        let data = BasicBlockData::new(terminator(call(test, Box::new([Spanned { node: bit, span }]), answer, next)), false);
        next = if index == 0 {
            blocks[dispatch] = data;
            dispatch
        } else {
            blocks.push(data)
        };
    }
    body
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_constant_and_argument_passes() {
        let spec = "a::transform=3,7,1; a::repeat=4294967295,0,arg2;";
        assert_eq!(
            parse(spec).unwrap(),
            [
                Replacement {
                    path: "a::transform".into(),
                    mul: 3,
                    add: 7,
                    passes: Passes::Const(1),
                },
                Replacement {
                    path: "a::repeat".into(),
                    mul: u32::MAX,
                    add: 0,
                    passes: Passes::Arg(2),
                },
            ]
        );
    }

    #[test]
    fn rejects_malformed_entries() {
        for spec in [
            "a::f",
            "a::f=1,2",
            "a::f=1,2,3,4",
            "a::f=x,2,3",
            "a::f=1,2,arg0",
            "a::f=-1,2,3",
        ] {
            assert!(parse(spec).is_err(), "{spec}");
        }
    }
}
