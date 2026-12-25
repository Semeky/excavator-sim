//! Frame-rate independent stepping with a bounded accumulator.

/// Default physics rate: 120 Hz, or 8.333 ms per step.
pub const DEFAULT_FIXED_DT: f32 = 1.0 / 120.0;
pub const DEFAULT_MAX_FRAME_DELTA_SECONDS: f32 = 0.1;
pub const DEFAULT_MAX_STEPS_PER_FRAME: u32 = 12;

/// Converts render-frame time into a whole number of fixed physics steps.
///
/// The accumulator keeps fractional time for the next frame. A long frame is capped at
/// `max_frame_delta_seconds`, and no more than `max_steps_per_frame` steps run in one frame;
/// leftover whole steps are dropped so a slow frame can never cause an unbounded catch-up loop.
#[derive(Clone, Copy, Debug)]
pub struct FixedTimestep {
    step_seconds: f64,
    accumulator: f64,
    max_frame_delta_seconds: f64,
    max_steps_per_frame: u32,
}

impl FixedTimestep {
    pub fn new(step_seconds: f32, max_steps_per_frame: u32, max_frame_delta_seconds: f32) -> Self {
        assert!(
            step_seconds.is_finite() && step_seconds > 0.0,
            "fixed physics step must be positive"
        );
        assert!(max_steps_per_frame > 0, "at least one step must be allowed");
        assert!(
            max_frame_delta_seconds.is_finite() && max_frame_delta_seconds > 0.0,
            "maximum frame delta must be positive"
        );
        Self {
            step_seconds: f64::from(step_seconds),
            accumulator: 0.0,
            max_frame_delta_seconds: f64::from(max_frame_delta_seconds),
            max_steps_per_frame,
        }
    }

    /// Advances the accumulator and calls `step` once per fixed interval.
    /// Returns the number of physics steps performed.
    pub fn advance(&mut self, frame_seconds: f32, mut step: impl FnMut()) -> u32 {
        let frame_seconds = f64::from(frame_seconds.max(0.0)).min(self.max_frame_delta_seconds);
        self.accumulator += frame_seconds;

        let mut steps = 0;
        while self.accumulator + 1.0e-12 >= self.step_seconds && steps < self.max_steps_per_frame {
            step();
            self.accumulator -= self.step_seconds;
            steps += 1;
        }

        if self.accumulator + 1.0e-12 >= self.step_seconds {
            // The frame hit the step budget: discard whole steps beyond the cap.
            self.accumulator = self.accumulator.rem_euclid(self.step_seconds);
        }
        steps
    }
}

impl Default for FixedTimestep {
    fn default() -> Self {
        Self::new(
            DEFAULT_FIXED_DT,
            DEFAULT_MAX_STEPS_PER_FRAME,
            DEFAULT_MAX_FRAME_DELTA_SECONDS,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sixty_fps_runs_two_120_hz_steps_and_keeps_no_remainder() {
        let mut clock = FixedTimestep::default();
        let mut steps = 0;
        for _ in 0..60 {
            steps += clock.advance(1.0 / 60.0, || {});
        }

        assert_eq!(steps, 120);
        assert!(clock.accumulator < 1.0e-6);
    }

    #[test]
    fn a_fractional_frame_is_carried_into_the_next_frame() {
        let mut clock = FixedTimestep::default();
        let mut steps = 0;

        assert_eq!(clock.advance(1.0 / 240.0, || steps += 1), 0);
        assert!(clock.accumulator > 0.0);
        assert_eq!(clock.advance(1.0 / 240.0, || steps += 1), 1);
        assert_eq!(steps, 1);
    }

    #[test]
    fn a_long_frame_is_capped_to_the_step_budget() {
        let mut clock = FixedTimestep::default();
        let mut steps = 0;

        let count = clock.advance(2.0, || steps += 1);

        assert!(count <= DEFAULT_MAX_STEPS_PER_FRAME);
        assert!(count >= DEFAULT_MAX_STEPS_PER_FRAME - 1);
        assert_eq!(steps, count);
        assert!(clock.accumulator < clock.step_seconds);
    }

    #[test]
    fn negative_frame_time_does_not_rewind_the_accumulator() {
        let mut clock = FixedTimestep::default();
        assert_eq!(clock.advance(-1.0, || panic!("must not step")), 0);
        assert_eq!(clock.accumulator, 0.0);
    }
}
