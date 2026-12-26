//! A range can drive a map when every access to the mutable slice uses
//! the index yielded by this iteration. Other slices remain read-only.

use rustc_middle::mir::{RawPtrKind, UnOp};

use super::*;

/// The exclusive end must be available before entering the CPU body.
#[derive(Clone, Copy, Debug)]
pub(crate) enum RangeEnd {
    Length,
    Argument(Local),
    Constant(u64),
}

fn output(place: &Place<'_>) -> bool {
    place.local == SLICE && matches!(place.projection.as_slice(), [ProjectionElem::Deref])
}

impl<'a, 'tcx> Recognizer<'a, 'tcx> {
    fn assignments(&self) -> impl Iterator<Item = (Local, &'a Rvalue<'tcx>)> {
        self.body.basic_blocks.iter().flat_map(|data| &data.statements).filter_map(|s| {
            let StatementKind::Assign(assign) = &s.kind else { return None };
            Some((assign.0.as_local()?, &assign.1))
        })
    }

    /// rustc emits this pointer solely to check an index against the slice length.
    pub(super) fn output_pointers(&self) -> HashSet<Local> {
        self.assignments().filter_map(|(local, value)| match value {
            Rvalue::RawPtr(RawPtrKind::FakeForPtrMetadata, place) if output(place) => Some(local),
            _ => None,
        }).collect()
    }

    pub(super) fn recognize_indexed(&self, pointers: HashSet<Local>) -> Result<Map> {
        let params = self.check_signature(false)?;
        self.check_parameters_unchanged()?;
        let calls = self.check_effects(false)?;
        let header = self.single_loop(&calls, "expected a single indexed loop")?;
        // Only a desugared for-loop owns its iterator exclusively. A user
        // calling next() can change the range between construction and use.
        let next = self.body.basic_blocks[header.next_block].terminator();
        if next.source_info.span.desugaring_kind() != Some(rustc_span::DesugaringKind::ForLoop) {
            return Err("drives the range iterator manually".into());
        }
        let mut plumbing = HashSet::new();
        let (into_iter, start, end) = self.range_bounds(header.receiver, &mut plumbing)?;
        if !matches!(start, Operand::Constant(c) if c.ty() == self.tcx.types.usize && integer_constant(c) == Some(0)) {
            return Err("indexes the output with a range other than `0usize..end`".into());
        }
        let mut chain = HashSet::from([into_iter]);
        let mut lengths = Vec::new();
        let end = self.range_end(end, &mut chain, &mut plumbing, &mut lengths)
            .ok_or("uses a computed range end")?;

        // Keep the original bounds checks. Their metadata comes from the
        // host, even when only a prefix is sent to the device.
        for (local, value) in self.assignments() {
            let Rvalue::UnaryOp(UnOp::PtrMetadata, operand) = value else { continue };
            if Self::operand_local(operand).is_some_and(|p| pointers.contains(&p))
                && translate::never_reassigned(self.body, local)
            {
                lengths.push(local);
            }
        }
        plumbing.extend(pointers);
        plumbing.extend(&lengths);
        let indices = self.iteration_indices(header.option.as_local().ok_or("expected an iterator result")?);
        let lane = Lane::Range { output: SLICE, indices, lengths };
        let traced = self.trace_slices(&params, lane, chain, plumbing)?;
        let mut map = self.translate_for(&params, &calls, header, traced)?;
        map.range = Some(end);
        Ok(map)
    }

    /// Accept only the standard slice length on a direct borrow of the output.
    fn output_length_receiver(&self, block: BasicBlock) -> Option<Local> {
        let TerminatorKind::Call { func, args, .. } = &self.body.basic_blocks[block].terminator().kind
        else { return None };
        let (def, _) = func.const_fn_def()?;
        if !self.tcx.is_lang_item(def, LangItem::SliceLen) {
            return None;
        }
        let receiver = Self::operand_local(&args[0].node)?;
        let (refs, calls) = self.definitions(receiver);
        match (refs.as_slice(), calls.as_slice()) {
            ([Rvalue::Ref(_, BorrowKind::Shared, p)], []) if output(p) => Some(receiver),
            _ => None,
        }
    }

    fn range_end(
        &self, end: &Operand<'tcx>, chain: &mut HashSet<BasicBlock>,
        plumbing: &mut HashSet<Local>, lengths: &mut Vec<Local>,
    ) -> Option<RangeEnd> {
        if let Operand::Constant(c) = end {
            return Some(RangeEnd::Constant(integer_constant(c)?.try_into().ok()?));
        }
        let mut local = Self::operand_local(end)?;
        for _ in 0..self.body.local_decls.len() {
            if self.is_parameter(local) {
                return Some(RangeEnd::Argument(local));
            }
            if !translate::never_reassigned(self.body, local) {
                return None;
            }
            let (assigned, returned) = self.definitions(local);
            match (assigned.as_slice(), returned.as_slice()) {
                ([Rvalue::Use(operand, _)], []) => local = Self::operand_local(operand)?,
                ([], [block]) => {
                    let receiver = self.output_length_receiver(*block)?;
                    chain.insert(*block);
                    plumbing.insert(receiver);
                    lengths.push(local);
                    return Some(RangeEnd::Length);
                }
                _ => return None,
            }
        }
        None
    }

    /// Follow only immutable copies of the payload of `next() -> Some(i)`.
    /// In particular, a value computed from i is not proof of independence.
    fn iteration_indices(&self, option: Local) -> HashSet<Local> {
        let mut copies = HashMap::<Local, Vec<Local>>::new();
        let mut pending = Vec::new();
        for (local, value) in self.assignments() {
            let Rvalue::Use(Operand::Copy(p) | Operand::Move(p), _) = value else { continue };
            match p.projection.as_slice() {
                [ProjectionElem::Downcast(_, variant), ProjectionElem::Field(field, _)]
                    if p.local == option && variant.as_u32() == 1 && field.as_usize() == 0 => pending.push(local),
                [] => copies.entry(p.local).or_default().push(local),
                _ => {}
            }
        }
        let mut indices = HashSet::new();
        while let Some(local) = pending.pop() {
            if translate::never_reassigned(self.body, local) && indices.insert(local) {
                pending.extend(copies.remove(&local).unwrap_or_default());
            }
        }
        indices
    }
}
