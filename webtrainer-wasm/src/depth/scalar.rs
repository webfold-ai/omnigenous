//! Scalar adapter for the pinned Apeiron cell. Parent indices are local to one example.
//! An inference tape counts operations but retains no nodes.
use apeiron::scalar::Ring;
use std::cell::{Cell, RefCell};

const NONE: usize = usize::MAX;
type Edge = (usize, f64);
const EMPTY: Edge = (NONE, 0.);

#[derive(Default, Clone, Copy, Debug)]
pub struct Work {
    pub forward: u64,
    pub backward: u64,
    pub optimizer: u64,
}
impl Work {
    pub fn total(self) -> u64 {
        self.forward + self.backward + self.optimizer
    }
    pub fn accumulate(&mut self, x: Self) {
        self.forward += x.forward;
        self.backward += x.backward;
        self.optimizer += x.optimizer;
    }
}

pub(super) struct Tape {
    train: bool,
    nodes: RefCell<Vec<[Edge; 2]>>,
    work: Cell<Work>,
}
impl Tape {
    pub fn new(train: bool) -> Self {
        Self {
            train,
            nodes: RefCell::new(Vec::new()),
            work: Cell::default(),
        }
    }
    fn push(&self, edges: [Edge; 2]) -> usize {
        let mut n = self.nodes.borrow_mut();
        n.push(edges);
        n.len() - 1
    }
    pub fn leaf(&self, value: f64) -> Num<'_> {
        Num {
            v: value,
            id: if self.train {
                self.push([EMPTY; 2])
            } else {
                NONE
            },
            tape: Some(self),
        }
    }
    pub fn work(&self) -> Work {
        self.work.get()
    }
    pub fn charge(&self, forward: u64, backward: u64) {
        let mut w = self.work.get();
        w.forward += forward;
        w.backward += backward;
        self.work.set(w);
    }
    pub fn gradient(&self, loss: Num, parameters: usize) -> Vec<f64> {
        let nodes = self.nodes.borrow();
        let mut g = vec![0.; nodes.len()];
        g[loss.id] = 1.;
        let mut cost = 0;
        for (i, edges) in nodes.iter().enumerate().rev() {
            let delta = g[i];
            for &(j, slope) in edges {
                if j != NONE {
                    g[j] += delta * slope;
                    cost += 2;
                }
            }
        }
        self.charge(0, cost);
        g.truncate(parameters);
        g
    }
}

#[derive(Clone, Copy)]
pub(super) struct Num<'a> {
    pub v: f64,
    id: usize,
    tape: Option<&'a Tape>,
}
impl PartialEq for Num<'_> {
    fn eq(&self, rhs: &Self) -> bool {
        self.v == rhs.v
    }
}
impl<'a> Num<'a> {
    pub const fn constant(v: f64) -> Self {
        Self {
            v,
            id: NONE,
            tape: None,
        }
    }
    fn op(self, rhs: Self, v: f64, slopes: impl FnOnce() -> (f64, f64), backward: u64) -> Self {
        let Some(tape) = self.tape.or(rhs.tape) else {
            return Self::constant(v);
        };
        let id = if tape.train {
            let (a, b) = slopes();
            tape.charge(1, backward);
            tape.push([(self.id, a), (rhs.id, b)])
        } else {
            tape.charge(1, 0);
            NONE
        };
        Self {
            v,
            id,
            tape: Some(tape),
        }
    }
    pub fn exp(self) -> Self {
        let v = self.v.exp();
        self.op(Self::ZERO, v, || (v, 0.), 0)
    }
    pub fn log(self) -> Self {
        self.op(Self::ZERO, self.v.ln(), || (1. / self.v, 0.), 1)
    }
    pub fn tanh(self) -> Self {
        let v = self.v.tanh();
        self.op(Self::ZERO, v, || (1. - v * v, 0.), 2)
    }
    pub fn inv(self) -> Self {
        let v = 1. / self.v;
        self.op(Self::ZERO, v, || (-v * v, 0.), 2)
    }
}
impl Ring for Num<'_> {
    const ZERO: Self = Self::constant(0.);
    const ONE: Self = Self::constant(1.);
    fn from_i64(i: i64) -> Self {
        Self::constant(i as f64)
    }
    fn add(self, rhs: Self) -> Self {
        self.op(rhs, self.v + rhs.v, || (1., 1.), 0)
    }
    fn sub(self, rhs: Self) -> Self {
        self.op(rhs, self.v - rhs.v, || (1., -1.), 0)
    }
    fn mul(self, rhs: Self) -> Self {
        self.op(rhs, self.v * rhs.v, || (rhs.v, self.v), 0)
    }
}
