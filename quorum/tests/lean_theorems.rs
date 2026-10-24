//! One test per theorem of `proof/Quorum.lean`, checked EXHAUSTIVELY over a bounded space (all event sequences up
//! to a length over a small replica-id alphabet, or all small lists). This is testing of a Rust port against the
//! statements of the Lean theorems; it is not a refinement proof and says nothing beyond the bounds.

use quorum::{dedup, form_quorum, heal_source, Event, Quorum, ReplicaId};

fn alphabet(ids: &[ReplicaId]) -> Vec<Event> {
    let mut a = Vec::new();
    for &r in ids {
        a.push(Event::Join(r));
    }
    for &r in ids {
        a.push(Event::Leave(r));
    }
    for &r in ids {
        a.push(Event::Ready(r));
    }
    a.push(Event::Commit);
    a.push(Event::Form);
    a
}

/// Visit every state reachable from `start` by at most `depth` events (every event sequence of length 0..=depth is
/// one visit). `f(prev, event, next)` is called for each transition; returns the number of transitions.
fn walk(s: &Quorum, depth: usize, ev: &[Event], f: &mut dyn FnMut(&Quorum, Event, &Quorum)) -> u64 {
    if depth == 0 {
        return 0;
    }
    let mut n = 0;
    for &e in ev {
        let t = s.step(e);
        f(s, e, &t);
        n += 1 + walk(&t, depth - 1, ev, f);
    }
    n
}

const MINS: [usize; 4] = [0, 1, 2, 3];

/// Sequences of length <= 6 over ids {1,2,3}: 11 events, sum 11^1..11^6 = 1,948,716 transitions per minimum.
fn big(f: &mut dyn FnMut(&Quorum, Event, &Quorum)) -> u64 {
    let ev = alphabet(&[1, 2, 3]);
    MINS.iter().map(|&m| walk(&Quorum::new(m), 6, &ev, f)).sum()
}

fn all_lists(alpha: &[ReplicaId], max_len: usize) -> Vec<Vec<ReplicaId>> {
    let mut out = vec![Vec::new()];
    let mut frontier = vec![Vec::new()];
    for _ in 0..max_len {
        let mut next = Vec::new();
        for l in &frontier {
            for &a in alpha {
                let mut m = l.clone();
                m.push(a);
                next.push(m);
            }
        }
        out.extend(next.iter().cloned());
        frontier = next;
    }
    out
}

#[test]
fn form_none_below() {
    // all participant lists of length <= 6 over ids 0..3 (5461 lists) x min 0..=7
    let lists = all_lists(&[0, 1, 2], 7);
    let mut checked = 0;
    for l in &lists {
        for min in 0..=8 {
            if dedup(l).len() < min {
                assert_eq!(form_quorum(min, l), None, "{l:?} min {min}");
                checked += 1;
            }
        }
    }
    assert!(checked > 10_000);
}

#[test]
fn form_size_and_members_mem() {
    let lists = all_lists(&[0, 1, 2], 7);
    let mut formed = 0;
    for l in &lists {
        for min in 0..=8 {
            if let Some(q) = form_quorum(min, l) {
                formed += 1;
                assert!(min <= q.len(), "form_size {l:?} {min}");
                for x in 0..5 {
                    assert_eq!(q.contains(&x), l.contains(&x), "form_members_mem {l:?}");
                }
                // distinct, first-occurrence order, and nothing else
                assert_eq!(q, dedup(l));
                for (i, a) in q.iter().enumerate() {
                    assert!(!q[..i].contains(a));
                }
            } else {
                assert!(dedup(l).len() < min);
            }
        }
    }
    assert!(formed > 1_000);
}

#[test]
fn gen_monotone_along_every_run() {
    let mut gen_up = 0u64;
    let n = big(&mut |a, _e, b| {
        assert!(a.gen <= b.gen);
        assert!(b.gen <= a.gen + 1);
        if b.gen > a.gen {
            gen_up += 1;
        }
    });
    assert_eq!(n, 4 * 1_948_716);
    assert!(gen_up > 0);
}

#[test]
fn same_gen_same_members_in_every_run() {
    // FormedInv at every reachable state: records at or below gen, and one member list per generation.
    let mut forms = 0u64;
    big(&mut |_a, _e, s| {
        for e in &s.formed {
            assert!(e.0 <= s.gen);
            for f in &s.formed {
                if e.0 == f.0 {
                    assert_eq!(e.1, f.1);
                }
            }
        }
        if _e == Event::Form && s.gen > _a.gen {
            forms += 1;
        }
    });
    assert!(forms > 0);
}

#[test]
fn commit_needs_ready() {
    let mut commits = 0u64;
    let mut rejected = 0u64;
    big(&mut |a, e, b| {
        if e == Event::Commit {
            if b.committed == a.committed + 1 {
                commits += 1;
                assert!(!a.members.is_empty());
                assert!(a.members.iter().all(|m| a.ready.contains(m)));
                assert!(b.ready.is_empty());
            } else {
                rejected += 1;
                assert_eq!(b, a, "a refused commit changes nothing");
            }
        }
    });
    assert!(commits > 0 && rejected > 0);
}

#[test]
fn can_commit_spec() {
    big(&mut |a, _e, _b| {
        let spec = !a.members.is_empty() && a.members.iter().all(|m| a.ready.contains(m));
        assert_eq!(a.can_commit(), spec);
    });
}

#[test]
fn leave_form_members() {
    // JoinInv holds at every reachable state, and for every reachable state s (depth <= 5) and every r:
    // members after [leave r, form] are old members, or joiners other than r.
    let ev = alphabet(&[1, 2, 3]);
    let mut states = 0u64;
    let mut changed = 0u64;
    for &m in &MINS {
        let start = Quorum::new(m);
        let mut check = |_a: &Quorum, _e: Event, s: &Quorum| {
            states += 1;
            for x in &s.pending {
                assert!(s.joiners.contains(x), "JoinInv");
            }
            for r in 1..=3 {
                let t = s.run(&[Event::Leave(r), Event::Form]);
                if t.members != s.members {
                    changed += 1;
                }
                for x in &t.members {
                    assert!(
                        s.members.contains(x) || (s.joiners.contains(x) && *x != r),
                        "{s:?} r={r}"
                    );
                }
            }
        };
        walk(&start, 5, &ev, &mut check);
    }
    assert!(states > 500_000);
    assert!(changed > 0);
}

#[test]
fn heal_source_is_a_max_step_member_and_exists_iff_nonempty() {
    // all lists of (id, step) pairs of length <= 5 with ids 0..3 and steps 0..3 (12 pairs, sum 12^0..12^5 = 271,453 lists)
    let pairs: Vec<(u32, u64)> = (0..3).flat_map(|i| (0..4).map(move |s| (i, s))).collect();
    let mut lists: Vec<Vec<(u32, u64)>> = vec![Vec::new()];
    let mut frontier = vec![Vec::new()];
    for _ in 0..5 {
        let mut next = Vec::new();
        for l in &frontier {
            for &p in &pairs {
                let mut m: Vec<(u32, u64)> = l.clone();
                m.push(p);
                next.push(m);
            }
        }
        lists.extend(next.iter().cloned());
        frontier = next;
    }
    assert_eq!(lists.len(), 271_453);
    for l in &lists {
        let h = heal_source(l);
        assert_eq!(h.is_some(), !l.is_empty());
        if let Some(p) = h {
            assert!(l.contains(&p));
            assert!(l.iter().all(|q| q.1 <= p.1));
            // ties keep the earlier pair
            let first_max = l.iter().find(|q| q.1 == p.1).unwrap();
            assert_eq!(*first_max, p);
        }
    }
}
