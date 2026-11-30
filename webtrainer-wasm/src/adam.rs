//! The moment update shared with FoldLm's native same-design baseline.
//! Regularization, if any, is part of the caller's gradient.
pub(crate) struct Adam {
    m: Vec<f64>,
    vel: Vec<f64>,
    step: i32,
}
impl Adam {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            m: vec![0.; n],
            vel: vec![0.; n],
            step: 0,
        }
    }
    pub(crate) fn update(&mut self, w: &mut [f64], g: &[f64], lr: f64) {
        assert_eq!(w.len(), self.m.len());
        assert_eq!(g.len(), w.len());
        self.step += 1;
        let (b1, b2, eps) = (0.9_f64, 0.999_f64, 1e-8_f64);
        let bc1 = 1.0 - b1.powi(self.step);
        let bc2 = 1.0 - b2.powi(self.step);
        for k in 0..w.len() {
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g[k];
            self.vel[k] = b2 * self.vel[k] + (1.0 - b2) * g[k] * g[k];
            let mh = self.m[k] / bc1;
            let vh = self.vel[k] / bc2;
            w[k] -= lr * mh / (vh.sqrt() + eps);
        }
    }
}
