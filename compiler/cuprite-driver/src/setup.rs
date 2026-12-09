//! A leading call that builds a read-only lookup table can run once on the
//! host. Match the call in both MIR bodies before moving the dispatch to its
//! normal return edge. The CPU fallback starts at the same continuation.

use std::collections::HashMap;

use rustc_middle::mir::{Body, Const, Local, Operand, Rvalue, StatementKind, TerminatorKind, START_BLOCK};
use rustc_middle::ty::{self, GenericArgsRef, TyCtxt, TypingEnv};
use rustc_span::{def_id::DefId, Span};

use crate::translate::{self, ParameterData};

#[derive(Clone, Copy)]
pub(crate) struct Setup {
    pub(crate) built: Local,
    pub(crate) optimized: Local,
}

/// Only a direct call into a fresh aggregate local needs both MIR bodies.
pub(crate) fn result(body: &Body<'_>) -> Option<Local> {
    let TerminatorKind::Call {
        func,
        destination,
        target: Some(_),
        ..
    } = &body.basic_blocks[START_BLOCK].terminator().kind
    else {
        return None;
    };
    func.const_fn_def()?;
    let local = destination.as_local()?;
    (local.as_usize() > body.arg_count
        && matches!(
            body.local_decls[local].ty.kind(),
            ty::Adt(..) | ty::Array(..) | ty::Tuple(..)
        ))
    .then_some(local)
}

#[derive(PartialEq)]
enum Argument<'tcx> {
    Constant(Const<'tcx>),
    Parameter(Local),
}

#[derive(PartialEq)]
struct EntryCall<'tcx> {
    callee: (DefId, GenericArgsRef<'tcx>),
    span: Span,
    arguments: Vec<Argument<'tcx>>,
}

/// Canonicalize the compiler's temporary copies when comparing the two
/// entry blocks. Scalar inputs cannot consume or retain the map's slices.
fn entry_call<'tcx>(tcx: TyCtxt<'tcx>, body: &Body<'tcx>) -> Option<EntryCall<'tcx>> {
    let entry = &body.basic_blocks[START_BLOCK];
    let terminator = entry.terminator();
    let TerminatorKind::Call { func, args, .. } = &terminator.kind else {
        return None;
    };
    let is_param = |local: Local| (1..=body.arg_count).contains(&local.as_usize());
    let scalar = |ty: ty::Ty<'tcx>| matches!(ty.kind(), ty::Int(_) | ty::Uint(_) | ty::Bool | ty::Float(_));
    let mut copies = HashMap::new();
    for statement in &entry.statements {
        match &statement.kind {
            StatementKind::StorageLive(_) | StatementKind::Nop => {}
            StatementKind::Assign(assign) => {
                let dest = assign.0.as_local()?;
                let Rvalue::Use(Operand::Copy(place), _) = &assign.1 else {
                    return None;
                };
                let source = place.as_local()?;
                if dest.as_usize() <= body.arg_count || !is_param(source) || !scalar(body.local_decls[source].ty) {
                    return None;
                }
                copies.insert(dest, source);
            }
            _ => return None,
        }
    }
    let mut arguments = Vec::new();
    for arg in args {
        if !scalar(arg.node.ty(body, tcx)) {
            return None;
        }
        arguments.push(match &arg.node {
            Operand::Constant(c) => Argument::Constant(c.const_),
            Operand::Copy(place) | Operand::Move(place) => {
                let local = place.as_local()?;
                Argument::Parameter(if is_param(local) { local } else { *copies.get(&local)? })
            }
            _ => return None,
        });
    }
    Some(EntryCall {
        callee: func.const_fn_def()?,
        span: terminator.source_info.span,
        arguments,
    })
}

pub(crate) fn match_call<'tcx>(
    tcx: TyCtxt<'tcx>,
    before: &Body<'tcx>,
    after: &Body<'tcx>,
) -> Option<(Setup, ParameterData)> {
    let (built, optimized) = (result(before)?, result(after)?);
    let ty = before.local_decls[built].ty;
    if ty != after.local_decls[optimized].ty
        || ty.needs_drop(tcx, TypingEnv::fully_monomorphized())
        || !translate::never_reassigned(before, built)
        || entry_call(tcx, before)? != entry_call(tcx, after)?
    {
        return None;
    }
    let data = translate::parameter_data(tcx, built, ty, true).ok()?;
    if data.tables.is_empty() {
        return None;
    }
    for body in [before, after] {
        if body
            .basic_blocks
            .iter()
            .any(|block| block.terminator().successors().any(|target| target == START_BLOCK))
        {
            return None;
        }
    }
    Some((Setup { built, optimized }, data))
}
