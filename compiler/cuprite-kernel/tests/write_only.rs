//! When can a map omit the old contents of its outputs?

use cuprite_kernel::{builder::Builder, shapes::writes_only, BinOp, Const, Rvalue, Terminator, Ty};

#[test]
fn both_branches_must_overwrite_the_element_unless_the_check_fails() {
    let (mut b, p) = Builder::new("conditional", &[Ty::U32, Ty::Bool]);
    let result = b.copy(p[0]);
    let (yes, no, join) = (b.block(), b.block(), b.block());
    b.branch(p[1], yes, no);
    b.switch_to(yes);
    b.set(result, Rvalue::Use(Const::int(Ty::U32, 7).into()));
    b.goto(join);
    b.switch_to(no);
    b.goto(join);
    b.switch_to(join);
    let mut stage = b.finish_function([result]).unwrap();
    assert!(!writes_only(&stage));
    stage.kernel.blocks[no.0 as usize].terminator = Terminator::Fail;
    assert!(writes_only(&stage));
    stage.kernel.blocks[no.0 as usize] = stage.kernel.blocks[yes.0 as usize].clone();
    assert!(writes_only(&stage));
}

#[test]
fn a_saved_copy_can_still_affect_another_result() {
    let (mut b, p) = Builder::new("saved", &[Ty::U32, Ty::U32]);
    let saved = b.copy(p[1]);
    b.set(p[1], Rvalue::Use(Const::int(Ty::U32, 0).into()));
    let result = b.binary(BinOp::Add, saved, p[1]);
    assert!(!writes_only(&b.finish_function([p[1], result]).unwrap()));
}

#[test]
fn the_old_value_can_decide_whether_a_check_fails() {
    let (mut b, p) = Builder::new("check", &[Ty::Bool]);
    let (pass, fail) = (b.block(), b.block());
    b.branch(p[0], pass, fail);
    b.switch_to(fail);
    b.fail();
    b.switch_to(pass);
    let result = b.copy(Const::bool(true));
    assert!(!writes_only(&b.finish_function([result]).unwrap()));
}

#[test]
fn a_store_can_expose_an_old_value_even_if_the_result_is_new() {
    let (mut b, p) = Builder::new("store", &[Ty::U32, Ty::Ptr]);
    b.store(p[1], p[0]);
    let result = b.copy(Const::int(Ty::U32, 7));
    assert!(!writes_only(&b.finish_function([result]).unwrap()));
}

#[test]
fn a_back_edge_can_bring_an_old_value_to_an_already_visited_block() {
    let (mut b, p) = Builder::new("loop", &[Ty::U32, Ty::Bool]);
    let result = b.copy(Const::int(Ty::U32, 0));
    let (head, body, done) = (b.block(), b.block(), b.block());
    b.goto(head);
    b.switch_to(head);
    b.branch(p[1], body, done);
    b.switch_to(body);
    b.set(result, Rvalue::Use(p[0].into()));
    b.set(p[1], Rvalue::Use(Const::bool(false).into()));
    b.goto(head);
    b.switch_to(done);
    assert!(!writes_only(&b.finish_function([result]).unwrap()));
}
