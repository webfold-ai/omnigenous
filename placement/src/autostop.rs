//! Autostop / autodown idle policy types and the idle-timer decision.
//!
//! Design and constants adapted from SkyPilot (Apache-2.0), `sky/skylet/autostop_lib.py` (`AutostopWaitFor`,
//! `AutostopConfig`), `sky/skylet/events.py` (`StopEvent._run`, `EVENT_INTERVAL_SECONDS = 60`),
//! `sky/resources.py` (`AutostopConfig.from_yaml_config`) and `sky/skylet/constants.py` (`TIME_UNITS`), at commit
//! f73b735cb1c062f2d95531d9327803362a5ca084 (2026-10-23). Rust port, modified: the timer is a pure value (the caller
//! supplies the clock and the activity reading), there is no skylet, sqlite, psutil or boot-time check.
//!
//! Why it matters here: idle time on a rented accelerator is billed. [`AutostopPolicy::idle_exposure_s`] is the longest
//! a finished cluster can sit billed before the timer fires, so a plan can price it, and `None` (no policy) says the
//! exposure is unbounded.

use cost_estimate::wire::{only, TermExt, T};
use cost_estimate::{Minor, Res};

/// `StopEvent.EVENT_INTERVAL_SECONDS`: the timer is only evaluated once a minute.
pub const EVENT_INTERVAL_S: f64 = 60.0;

/// `AutostopWaitFor`: which activity resets the idle timer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitFor {
    /// Jobs and open SSH sessions both keep the cluster busy. SkyPilot's default (`DEFAULT_AUTOSTOP_WAIT_FOR`).
    JobsAndSsh,
    /// Only jobs (including managed jobs) keep it busy.
    Jobs,
    /// Nothing does: stop unconditionally once the idle time has passed since the last reset.
    None,
}

impl WaitFor {
    pub fn name(self) -> &'static str {
        match self {
            WaitFor::JobsAndSsh => "jobs_and_ssh",
            WaitFor::Jobs => "jobs",
            WaitFor::None => "none",
        }
    }

    /// Case-insensitive, as `AutostopWaitFor.from_str`.
    pub fn parse(x: &str) -> Res<WaitFor> {
        [WaitFor::JobsAndSsh, WaitFor::Jobs, WaitFor::None]
            .into_iter()
            .find(|w| w.name() == x.to_ascii_lowercase())
            .ok_or_else(|| format!("autostop wait_for '{x}' is not one of jobs_and_ssh, jobs, none"))
    }
}

/// Idle policy of a cluster. `idle_minutes: None` is `autostop: false` (disabled).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutostopPolicy {
    pub idle_minutes: Option<u32>,
    /// Tear down (autodown) instead of stop. A stopped cluster still bills its disks; a downed one does not.
    pub down: bool,
    pub wait_for: WaitFor,
}

/// `sky/skylet/constants.py` `TIME_UNITS`, in minutes.
fn minutes_per_unit(u: char) -> Option<u64> {
    match u {
        'm' => Some(1),
        'h' => Some(60),
        'd' => Some(24 * 60),
        'w' => Some(7 * 24 * 60),
        _ => None,
    }
}

/// `parse_time_minutes`: `30m`, `2h`, `1d`, `1w`; a plain number is minutes.
pub fn parse_minutes(s: &str) -> Res<u32> {
    let s = s.trim();
    let bad = || format!("autostop time '{s}': expected digits with an optional unit m, h, d or w (plain numbers are minutes)");
    let (digits, unit) = match s.chars().last() {
        Some(c) if c.is_ascii_alphabetic() => (&s[..s.len() - 1], c.to_ascii_lowercase()),
        _ => (s, 'm'),
    };
    let n: u64 = digits.parse().map_err(|_| bad())?;
    let per = minutes_per_unit(unit).ok_or_else(bad)?;
    u32::try_from(n.checked_mul(per).ok_or_else(bad)?).map_err(|_| bad())
}

impl AutostopPolicy {
    pub const fn disabled() -> AutostopPolicy {
        AutostopPolicy { idle_minutes: None, down: false, wait_for: WaitFor::JobsAndSsh }
    }

    pub fn after_minutes(idle_minutes: u32, down: bool) -> AutostopPolicy {
        AutostopPolicy { idle_minutes: Some(idle_minutes), down, wait_for: WaitFor::JobsAndSsh }
    }

    pub fn enabled(&self) -> bool {
        self.idle_minutes.is_some()
    }

    /// The YAML forms of `AutostopConfig.from_yaml_config`: `false`, `true` (enabled, 0 idle minutes, the CLI default),
    /// an integer or a time string (minutes, stop), or a mapping `{idle_minutes, down, wait_for}`. The deprecated
    /// `hook` keys are not part of this crate and are refused.
    pub fn from_term(t: &T, w: &str) -> Res<AutostopPolicy> {
        if let Some(b) = t.as_bool() {
            return Ok(if b { AutostopPolicy::after_minutes(0, false) } else { AutostopPolicy::disabled() });
        }
        if let Some(s) = t.as_str() {
            return Ok(AutostopPolicy::after_minutes(parse_minutes(s).map_err(|e| format!("{w}: {e}"))?, false));
        }
        if let Some(n) = t.as_num_text() {
            return Ok(AutostopPolicy::after_minutes(parse_minutes(n).map_err(|e| format!("{w}: {e}"))?, false));
        }
        only(t, &["idle_minutes", "down", "wait_for"], w)?;
        let idle = match t.get("idle_minutes") {
            None => 0,
            Some(v) => {
                let n = v.as_num_text().ok_or(format!("{w}.idle_minutes: expected a whole number >= 0"))?;
                n.parse::<u32>().map_err(|_| format!("{w}.idle_minutes: expected a whole number >= 0"))?
            }
        };
        let down = match t.get("down") {
            None => false,
            Some(v) => v.as_bool().ok_or(format!("{w}.down: expected true or false"))?,
        };
        let wait_for = match t.get("wait_for") {
            None => WaitFor::JobsAndSsh,
            Some(v) => WaitFor::parse(v.as_str().ok_or(format!("{w}.wait_for: expected text"))?).map_err(|e| format!("{w}: {e}"))?,
        };
        Ok(AutostopPolicy { idle_minutes: Some(idle), down, wait_for })
    }

    /// The longest a cluster with nothing to do can stay billed: the idle threshold plus one evaluation interval (the
    /// timer is only looked at every [`EVENT_INTERVAL_S`]). `None` when autostop is off: unbounded, not zero.
    pub fn idle_exposure_s(&self) -> Option<f64> {
        self.idle_minutes.map(|m| f64::from(m) * 60.0 + EVENT_INTERVAL_S)
    }

    /// Worst-case money billed while idle at `hourly` (all nodes), rounded half to even. `None` when unbounded.
    pub fn idle_cost(&self, hourly: Minor) -> Option<Minor> {
        let s = self.idle_exposure_s()?;
        Minor::from_f64_half_even(hourly.to_f64_lossy() * s / 3600.0).ok()
    }
}

/// What the cluster is doing right now, as the timer reads it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Activity {
    /// A cluster job is running (`not job_lib.is_cluster_idle()`).
    pub jobs_running: bool,
    /// Managed jobs are alive on this cluster (`get_num_alive_jobs()`).
    pub managed_jobs_alive: bool,
    /// An interactive SSH session is open.
    pub ssh_sessions: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// No policy: the timer is held at "just active".
    Disabled,
    /// Not idle (or not yet idle long enough); `idle_minutes` is how long it has been idle, -1 when busy.
    Waiting { idle_minutes: i64 },
    /// The threshold is reached: stop, or tear down when `down`.
    Fire { down: bool },
}

/// `StopEvent._run` as a pure state machine. The caller ticks it about every [`EVENT_INTERVAL_S`] with the clock.
#[derive(Clone, Debug)]
pub struct IdleTimer {
    policy: AutostopPolicy,
    last_active_s: f64,
}

impl IdleTimer {
    /// Starting the timer counts as activity (`StopEvent.__init__`).
    pub fn new(policy: AutostopPolicy, now_s: f64) -> IdleTimer {
        IdleTimer { policy, last_active_s: now_s }
    }

    /// A job submission resets the timer (handled in the backend upstream).
    pub fn touch(&mut self, now_s: f64) {
        self.last_active_s = now_s;
    }

    /// Replaces the policy. Per the `StopEvent` docstring the timer is reset when a first setting is made, or the last
    /// one was a cancel; this resets whenever the old policy was disabled and always on a change of threshold.
    pub fn set_policy(&mut self, policy: AutostopPolicy, now_s: f64) {
        if !self.policy.enabled() || self.policy.idle_minutes != policy.idle_minutes {
            self.last_active_s = now_s;
        }
        self.policy = policy;
    }

    pub fn tick(&mut self, now_s: f64, activity: &Activity) -> Verdict {
        let Some(threshold) = self.policy.idle_minutes else {
            self.last_active_s = now_s;
            return Verdict::Disabled;
        };
        let ignore_idle_check = self.policy.wait_for == WaitFor::None;
        let busy =
            activity.jobs_running || activity.managed_jobs_alive || (self.policy.wait_for == WaitFor::JobsAndSsh && activity.ssh_sessions);
        let minutes = if ignore_idle_check || !busy {
            ((now_s - self.last_active_s) / 60.0).floor() as i64
        } else {
            self.last_active_s = now_s;
            -1
        };
        if minutes >= i64::from(threshold) {
            Verdict::Fire { down: self.policy.down }
        } else {
            Verdict::Waiting { idle_minutes: minutes }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cost_estimate::wire::parse_yaml_text;

    fn pol(src: &str) -> Res<AutostopPolicy> {
        AutostopPolicy::from_term(&parse_yaml_text(src)?, "autostop")
    }

    #[test]
    fn time_units_follow_constants_time_units() {
        assert_eq!(parse_minutes("30").unwrap(), 30);
        assert_eq!(parse_minutes("30m").unwrap(), 30);
        assert_eq!(parse_minutes("2h").unwrap(), 120);
        assert_eq!(parse_minutes("1d").unwrap(), 1440);
        assert_eq!(parse_minutes("1w").unwrap(), 10_080);
        for bad in ["", "h", "1.5h", "5s", "-3", "1x"] {
            assert!(parse_minutes(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn yaml_forms_match_from_yaml_config() {
        assert_eq!(pol("false").unwrap(), AutostopPolicy::disabled());
        assert_eq!(pol("true").unwrap(), AutostopPolicy::after_minutes(0, false));
        assert_eq!(pol("15").unwrap(), AutostopPolicy::after_minutes(15, false));
        assert_eq!(pol("2h").unwrap(), AutostopPolicy::after_minutes(120, false));
        let m = pol("idle_minutes: 10\ndown: true\nwait_for: JOBS\n").unwrap();
        assert_eq!(m, AutostopPolicy { idle_minutes: Some(10), down: true, wait_for: WaitFor::Jobs });
        assert_eq!(pol("down: true\n").unwrap().idle_minutes, Some(0), "a mapping enables autostop; idle_minutes defaults to 0");
        assert!(pol("idle_minutes: -1\n").is_err());
        assert!(pol("hook: echo\n").unwrap_err().contains("unknown key 'hook'"));
        assert!(pol("wait_for: sometimes\n").is_err());
    }

    #[test]
    fn exposure_is_the_threshold_plus_one_tick_and_unbounded_when_off() {
        let p = AutostopPolicy::after_minutes(5, true);
        assert_eq!(p.idle_exposure_s(), Some(360.0));
        // 3,600,000 micro-USD per hour for 360 s is 360,000.
        assert_eq!(p.idle_cost(Minor::new(3_600_000)), Some(Minor::new(360_000)));
        assert_eq!(AutostopPolicy::disabled().idle_exposure_s(), None);
        assert_eq!(AutostopPolicy::disabled().idle_cost(Minor::new(1)), None);
    }

    #[test]
    fn timer_fires_at_the_threshold_and_a_busy_tick_resets_it() {
        let mut t = IdleTimer::new(AutostopPolicy::after_minutes(5, false), 0.0);
        let idle = Activity::default();
        assert_eq!(t.tick(60.0, &idle), Verdict::Waiting { idle_minutes: 1 });
        assert_eq!(t.tick(299.0, &idle), Verdict::Waiting { idle_minutes: 4 }, "floor(299 / 60) = 4 < 5");
        assert_eq!(t.tick(300.0, &idle), Verdict::Fire { down: false });
        // A job running at t = 240 resets the clock: the next idle fire is 300 s later, not at 300.
        let mut t = IdleTimer::new(AutostopPolicy::after_minutes(5, true), 0.0);
        assert_eq!(t.tick(240.0, &Activity { jobs_running: true, ..Activity::default() }), Verdict::Waiting { idle_minutes: -1 });
        assert_eq!(t.tick(500.0, &idle), Verdict::Waiting { idle_minutes: 4 });
        assert_eq!(t.tick(540.0, &idle), Verdict::Fire { down: true });
        // Managed jobs also count as busy.
        let mut t = IdleTimer::new(AutostopPolicy::after_minutes(1, false), 0.0);
        assert_eq!(t.tick(600.0, &Activity { managed_jobs_alive: true, ..Activity::default() }), Verdict::Waiting { idle_minutes: -1 });
    }

    #[test]
    fn wait_for_decides_what_resets_the_timer() {
        let ssh = Activity { ssh_sessions: true, ..Activity::default() };
        let mut both = IdleTimer::new(AutostopPolicy::after_minutes(1, false), 0.0);
        assert_eq!(both.tick(600.0, &ssh), Verdict::Waiting { idle_minutes: -1 }, "jobs_and_ssh: an ssh session keeps it alive");
        let mut jobs = IdleTimer::new(AutostopPolicy { wait_for: WaitFor::Jobs, ..AutostopPolicy::after_minutes(1, false) }, 0.0);
        assert_eq!(jobs.tick(600.0, &ssh), Verdict::Fire { down: false }, "jobs: ssh is ignored");
        let running = Activity { jobs_running: true, ..Activity::default() };
        let mut none = IdleTimer::new(AutostopPolicy { wait_for: WaitFor::None, ..AutostopPolicy::after_minutes(1, true) }, 0.0);
        assert_eq!(none.tick(600.0, &running), Verdict::Fire { down: true }, "none: even a running job does not delay it");
    }

    #[test]
    fn disabled_policy_holds_the_timer_and_enabling_starts_it_fresh() {
        let mut t = IdleTimer::new(AutostopPolicy::disabled(), 0.0);
        assert_eq!(t.tick(10_000.0, &Activity::default()), Verdict::Disabled);
        t.set_policy(AutostopPolicy::after_minutes(5, false), 10_000.0);
        assert_eq!(
            t.tick(10_060.0, &Activity::default()),
            Verdict::Waiting { idle_minutes: 1 },
            "idle time before enabling does not count"
        );
        t.touch(10_100.0);
        assert_eq!(t.tick(10_130.0, &Activity::default()), Verdict::Waiting { idle_minutes: 0 });
    }
}
