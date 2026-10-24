//! The three divergences the Lean header records between the model and upstream torchft `quorum_compute`, each
//! tested with the option off (Lean model) and on (upstream behaviour).

use quorum::{Event, Options, Quorum};

fn join_all(q: &mut Quorum, ids: &[u32]) {
    for &i in ids {
        q.apply(Event::Join(i));
    }
}

/// A quorum {1} formed with min 1, then min raised to 2 and replica 1 joins again.
fn after_prev_quorum(opts: Options) -> Quorum {
    let mut q = Quorum::with_options(1, opts);
    q.set_healthy(&[1]);
    join_all(&mut q, &[1]);
    assert!(matches!(q.apply(Event::Form), quorum::Outcome::Formed(1)));
    q.min_replicas = 2;
    q.set_healthy(&[1]);
    join_all(&mut q, &[1]);
    q
}

#[test]
fn fast_quorum_off_applies_the_minimum_gate() {
    let mut q = after_prev_quorum(Options::MODEL);
    assert_eq!(q.apply(Event::Form), quorum::Outcome::FormRejected);
    assert_eq!(q.gen, 1);
}

#[test]
fn fast_quorum_on_skips_the_minimum_gate() {
    let mut q = after_prev_quorum(Options {
        fast_quorum: true,
        ..Options::MODEL
    });
    assert_eq!(q.apply(Event::Form), quorum::Outcome::Formed(2));
    assert_eq!(q.members, vec![1]);
    assert!(
        q.members.len() < q.min_replicas,
        "form_none_below does not hold with the shortcut"
    );
}

#[test]
fn fast_quorum_needs_every_previous_member_healthy_and_participating() {
    let mut q = Quorum::with_options(
        1,
        Options {
            fast_quorum: true,
            ..Options::MODEL
        },
    );
    q.set_healthy(&[1, 2]);
    join_all(&mut q, &[1, 2]);
    q.apply(Event::Form);
    q.min_replicas = 3;
    // only 1 rejoins: 2 is missing, so the shortcut is not taken and the min check (1 < 3) refuses
    join_all(&mut q, &[1]);
    assert_eq!(q.apply(Event::Form), quorum::Outcome::FormRejected);
    // 2 is no longer healthy but still a previous member: shortcut not taken either
    q.set_healthy(&[1]);
    join_all(&mut q, &[2]);
    assert_eq!(q.apply(Event::Form), quorum::Outcome::FormRejected);
}

#[test]
fn half_healthy_off_allows_a_minority_quorum() {
    let mut q = Quorum::new(2);
    q.set_healthy(&[1, 2, 3, 4, 5]);
    join_all(&mut q, &[1, 2]);
    assert_eq!(q.apply(Event::Form), quorum::Outcome::Formed(1));
}

#[test]
fn half_healthy_on_refuses_half_or_less_and_accepts_more_than_half() {
    let on = Options {
        half_healthy_check: true,
        ..Options::MODEL
    };
    // 2 of 5: 2 <= 5/2 = 2 refused
    let mut q = Quorum::with_options(2, on.clone());
    q.set_healthy(&[1, 2, 3, 4, 5]);
    join_all(&mut q, &[1, 2]);
    assert_eq!(q.apply(Event::Form), quorum::Outcome::FormRejected);
    // 3 of 5 accepted
    join_all(&mut q, &[3]);
    assert_eq!(q.apply(Event::Form), quorum::Outcome::Formed(1));
    // exactly half (2 of 4) refused, 3 of 4 accepted
    let mut q = Quorum::with_options(2, on);
    q.set_healthy(&[1, 2, 3, 4]);
    join_all(&mut q, &[1, 2]);
    assert_eq!(q.apply(Event::Form), quorum::Outcome::FormRejected);
    join_all(&mut q, &[3]);
    assert_eq!(q.apply(Event::Form), quorum::Outcome::Formed(1));
}

#[test]
fn join_timeout_off_forms_without_waiting() {
    let mut q = Quorum::new(2);
    q.set_healthy(&[1, 2, 3]);
    join_all(&mut q, &[1, 2]);
    assert_eq!(q.apply(Event::Form), quorum::Outcome::Formed(1));
}

#[test]
fn join_timeout_on_waits_for_stragglers_then_forms() {
    let on = Options {
        join_timeout_ms: Some(100),
        ..Options::MODEL
    };
    let mut q = Quorum::with_options(2, on.clone());
    q.set_healthy(&[1, 2, 3]);
    q.set_now(10);
    join_all(&mut q, &[1]);
    q.set_now(40);
    join_all(&mut q, &[2]);
    q.set_now(109);
    assert_eq!(
        q.apply(Event::Form),
        quorum::Outcome::FormRejected,
        "99 ms since the first join"
    );
    q.set_now(110);
    assert_eq!(
        q.apply(Event::Form),
        quorum::Outcome::Formed(1),
        "100 ms since the first join"
    );
    // when every healthy replica has joined there is no waiting
    let mut q = Quorum::with_options(2, on);
    q.set_healthy(&[1, 2]);
    q.set_now(0);
    join_all(&mut q, &[1, 2]);
    assert_eq!(q.apply(Event::Form), quorum::Outcome::Formed(1));
}

#[test]
fn unhealthy_participants_are_excluded_only_when_an_option_is_on() {
    let mut off = Quorum::new(1);
    off.set_healthy(&[1]);
    join_all(&mut off, &[1, 9]);
    off.apply(Event::Form);
    assert!(off.members.contains(&9));
    let mut on = Quorum::with_options(
        1,
        Options {
            half_healthy_check: true,
            ..Options::MODEL
        },
    );
    on.set_healthy(&[1]);
    join_all(&mut on, &[1, 9]);
    on.apply(Event::Form);
    assert_eq!(on.members, vec![1]);
}

#[test]
fn options_default_is_the_lean_model() {
    assert_eq!(Options::default(), Options::MODEL);
    assert!(!Options::MODEL.any());
    assert!(Options::upstream(1).any());
}

#[test]
fn without_the_fast_path_the_gates_only_make_the_model_stricter() {
    // exhaustive over sequences of length <= 5 over ids {1,2,3}, healthy = {1,2,3}: with the timeout and the half
    // check on (fast quorum off) every formed quorum still has >= min members, generation never decreases, and the
    // formed record has one member list per generation.
    let opts = Options {
        fast_quorum: false,
        join_timeout_ms: Some(1),
        half_healthy_check: true,
    };
    let mut ev = Vec::new();
    for r in 1..=3 {
        ev.push(Event::Join(r));
        ev.push(Event::Leave(r));
        ev.push(Event::Ready(r));
    }
    ev.push(Event::Commit);
    ev.push(Event::Form);
    fn go(s: &Quorum, d: usize, ev: &[Event], n: &mut u64) {
        if d == 0 {
            return;
        }
        for &e in ev {
            let t = s.step(e);
            *n += 1;
            assert!(s.gen <= t.gen);
            for (g, m) in &t.formed {
                assert!(m.len() >= t.min_replicas);
                assert!(t.formed.iter().all(|(h, k)| h != g || k == m));
            }
            go(&t, d - 1, ev, n);
        }
    }
    for min in 1..=3 {
        let mut q = Quorum::with_options(min, opts.clone());
        q.set_healthy(&[1, 2, 3]);
        let mut n = 0;
        go(&q, 5, &ev, &mut n);
        assert_eq!(n, (1..=5).map(|k| 11u64.pow(k)).sum::<u64>());
    }
}
