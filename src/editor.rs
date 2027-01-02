//! Dependency-free in-window editor for soil materials and simulation settings.
//!
//! The editor owns plain UI state only. It never creates GPU resources and never steps
//! physics: it builds [`UiVertex`] geometry for the existing HUD pipeline, hit-tests mouse
//! input against the same logical layout, and returns a small outcome to the application,
//! which decides when a particle scene has to be rebuilt.
//!
//! Material, particle-count and drop-height edits are *staged*: they are applied when the
//! application restarts the particle scene (the RESTART button, R, or F4), and
//! until then the displayed scene keeps the previously applied configuration. The display
//! modes (1/2/3 and their buttons) are the one exception: they take effect immediately
//! because they only change how the renderer draws the existing particles.

use crate::hud::{append_rectangle, append_text, text_width, UiVertex};
use crate::particle_view::ParticleDisplayMode;
use simp_particles::{ParticleMaterial, SoilPreset};
use std::time::Instant;

/// Smallest number of particles the editor can request for a scene.
pub const MIN_PARTICLE_COUNT: usize = 256;
/// Largest number of particles the editor can request for a scene.
pub const MAX_PARTICLE_COUNT: usize = 8_192;
/// Normal increment of the particle-count control (Shift multiplies it by four).
pub const PARTICLE_COUNT_STEP: usize = 256;
/// Default particle count of the GPU scene.
pub const DEFAULT_PARTICLE_COUNT: usize = crate::particles::GPU_PARTICLE_COUNT;
/// Above this count the CPU solver is noticeably slower than real time on typical hardware.
pub const CPU_COUNT_WARNING_THRESHOLD: usize = 2_048;
/// Lowest drop/spawn height selectable in the editor, in metres.
pub const MIN_DROP_HEIGHT: f32 = 0.5;
/// Highest drop/spawn height selectable in the editor, in metres.
pub const MAX_DROP_HEIGHT: f32 = 8.0;
/// Normal increment of the drop-height control (Shift multiplies it by four).
pub const DROP_HEIGHT_STEP: f32 = 0.25;
/// Default gap between the lowest grain surface and the floor, in metres.
pub const DEFAULT_DROP_HEIGHT: f32 = 0.5;

// Editor-safe material ranges. They are finite and chosen so every reachable material
// satisfies all invariants checked by `SoilMaterial::validate()`.
const MIN_DENSITY: f32 = 400.0;
const MAX_DENSITY: f32 = 4_000.0;
const MAX_FRICTION: f32 = 2.0;
const MAX_COHESION: f32 = 100_000.0;
const MIN_STIFFNESS: f32 = 1_000.0;
const MAX_STIFFNESS: f32 = 200_000.0;
const MAX_LINEAR_DRAG: f32 = 10.0;
const MAX_BOND_MODULUS: f32 = 5_000_000.0;
const MAX_BOND_TENSILE: f32 = 500_000.0;
const MAX_BOND_COMPRESSIVE: f32 = 1_000_000.0;
const MAX_BOND_SHEAR: f32 = 500_000.0;
// `forms_bonds()` requires positive compressive and shear strength. These lower bounds are
// enforced automatically while the bond-forming modulus/tensile pair is positive, so no
// sequence of +/- clicks can create a material that fails `validate()`.
const MIN_BONDED_COMPRESSIVE: f32 = 10_000.0;
const MIN_BONDED_SHEAR: f32 = 5_000.0;

/// One editable physical property of a [`ParticleMaterial`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialField {
    Density,
    StaticFriction,
    DynamicFriction,
    Restitution,
    Cohesion,
    Stiffness,
    Damping,
    RollingResistance,
    LinearDrag,
    BondModulus,
    BondTensileStrength,
    BondCompressiveStrength,
    BondShearStrength,
    BondDamping,
}

#[derive(Clone, Copy, Debug)]
struct FieldSpec {
    min: f32,
    max: f32,
    step: f32,
    coarse_step: f32,
    decimals: u32,
}

impl MaterialField {
    /// Every material property, in the order shown in the panel.
    pub const ALL: [Self; 14] = [
        Self::Density,
        Self::StaticFriction,
        Self::DynamicFriction,
        Self::Restitution,
        Self::Cohesion,
        Self::Stiffness,
        Self::Damping,
        Self::RollingResistance,
        Self::LinearDrag,
        Self::BondModulus,
        Self::BondTensileStrength,
        Self::BondCompressiveStrength,
        Self::BondShearStrength,
        Self::BondDamping,
    ];

    /// Short uppercase label shown in the panel.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Density => "PARTICLE DENSITY",
            Self::StaticFriction => "STATIC FRICTION",
            Self::DynamicFriction => "DYNAMIC FRICTION",
            Self::Restitution => "RESTITUTION",
            Self::Cohesion => "COHESION",
            Self::Stiffness => "STIFFNESS",
            Self::Damping => "DAMPING",
            Self::RollingResistance => "ROLLING RESIST.",
            Self::LinearDrag => "LINEAR DRAG",
            Self::BondModulus => "BOND MODULUS",
            Self::BondTensileStrength => "BOND TENSILE",
            Self::BondCompressiveStrength => "BOND COMPRESSIVE",
            Self::BondShearStrength => "BOND SHEAR",
            Self::BondDamping => "BOND DAMPING",
        }
    }

    fn spec(self) -> FieldSpec {
        match self {
            Self::Density => FieldSpec {
                min: MIN_DENSITY,
                max: MAX_DENSITY,
                step: 400.0,
                coarse_step: 1_000.0,
                decimals: 0,
            },
            Self::StaticFriction | Self::DynamicFriction => FieldSpec {
                min: 0.0,
                max: MAX_FRICTION,
                step: 0.1,
                coarse_step: 0.4,
                decimals: 2,
            },
            Self::Restitution | Self::Damping | Self::RollingResistance | Self::BondDamping => {
                FieldSpec {
                    min: 0.0,
                    max: 1.0,
                    step: 0.1,
                    coarse_step: 0.4,
                    decimals: 2,
                }
            }
            Self::Cohesion => FieldSpec {
                min: 0.0,
                max: MAX_COHESION,
                step: 300.0,
                coarse_step: 3_000.0,
                decimals: 0,
            },
            Self::Stiffness => FieldSpec {
                min: MIN_STIFFNESS,
                max: MAX_STIFFNESS,
                step: 10_000.0,
                coarse_step: 40_000.0,
                decimals: 0,
            },
            Self::LinearDrag => FieldSpec {
                min: 0.0,
                max: MAX_LINEAR_DRAG,
                step: 0.1,
                coarse_step: 0.4,
                decimals: 2,
            },
            Self::BondModulus => FieldSpec {
                min: 0.0,
                max: MAX_BOND_MODULUS,
                step: 250_000.0,
                coarse_step: 1_000_000.0,
                decimals: 0,
            },
            Self::BondTensileStrength => FieldSpec {
                min: 0.0,
                max: MAX_BOND_TENSILE,
                step: 20_000.0,
                coarse_step: 100_000.0,
                decimals: 0,
            },
            Self::BondCompressiveStrength => FieldSpec {
                min: 0.0,
                max: MAX_BOND_COMPRESSIVE,
                step: 80_000.0,
                coarse_step: 320_000.0,
                decimals: 0,
            },
            Self::BondShearStrength => FieldSpec {
                min: 0.0,
                max: MAX_BOND_SHEAR,
                step: 20_000.0,
                coarse_step: 100_000.0,
                decimals: 0,
            },
        }
    }

    /// Current raw value of this property in a material.
    pub fn get(self, material: &ParticleMaterial) -> f32 {
        match self {
            Self::Density => material.density,
            Self::StaticFriction => material.static_friction,
            Self::DynamicFriction => material.dynamic_friction,
            Self::Restitution => material.restitution,
            Self::Cohesion => material.cohesion,
            Self::Stiffness => material.stiffness,
            Self::Damping => material.damping,
            Self::RollingResistance => material.rolling_resistance,
            Self::LinearDrag => material.linear_drag,
            Self::BondModulus => material.bond_modulus,
            Self::BondTensileStrength => material.bond_tensile_strength,
            Self::BondCompressiveStrength => material.bond_compressive_strength,
            Self::BondShearStrength => material.bond_shear_strength,
            Self::BondDamping => material.bond_damping,
        }
    }

    fn set(self, material: &mut ParticleMaterial, value: f32) {
        match self {
            Self::Density => material.density = value,
            Self::StaticFriction => material.static_friction = value,
            Self::DynamicFriction => material.dynamic_friction = value,
            Self::Restitution => material.restitution = value,
            Self::Cohesion => material.cohesion = value,
            Self::Stiffness => material.stiffness = value,
            Self::Damping => material.damping = value,
            Self::RollingResistance => material.rolling_resistance = value,
            Self::LinearDrag => material.linear_drag = value,
            Self::BondModulus => material.bond_modulus = value,
            Self::BondTensileStrength => material.bond_tensile_strength = value,
            Self::BondCompressiveStrength => material.bond_compressive_strength = value,
            Self::BondShearStrength => material.bond_shear_strength = value,
            Self::BondDamping => material.bond_damping = value,
        }
    }

    /// Human-readable value with its physical unit, as drawn in the panel.
    pub fn format_value(self, material: &ParticleMaterial) -> String {
        let value = self.get(material);
        match self {
            Self::Density => format!("{value:.0} KG/M3"),
            Self::StaticFriction
            | Self::DynamicFriction
            | Self::Restitution
            | Self::Damping
            | Self::RollingResistance
            | Self::BondDamping => format!("{value:.2}"),
            Self::Cohesion => format!("{value:.0} PA"),
            Self::Stiffness => format!("{value:.0} N/M"),
            Self::LinearDrag => format!("{value:.2} 1/S"),
            Self::BondModulus => format!("{:.2} MPA", value / 1.0e6),
            Self::BondTensileStrength | Self::BondCompressiveStrength | Self::BondShearStrength => {
                format!("{:.1} KPA", value / 1.0e3)
            }
        }
    }
}

/// Everything needed to build a particle scene. The display mode deliberately lives
/// outside this structure because it applies live and never requires a restart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimulationConfig {
    /// Number of grains in the bonded clod.
    pub particle_count: usize,
    /// Complete editable soil material (including bond parameters).
    pub material: ParticleMaterial,
    /// Gap between the lowest grain surface and the floor at the first frame, in metres.
    pub drop_height: f32,
}

impl SimulationConfig {
    /// The original interactive start: 2048 GPU-ready grains of dry soil, 2.0 m above the floor.
    pub const DEFAULT: Self = Self {
        particle_count: DEFAULT_PARTICLE_COUNT,
        material: ParticleMaterial::DRY_SOIL,
        drop_height: DEFAULT_DROP_HEIGHT,
    };

    /// Returns a copy clamped to the editor's safe ranges with every material invariant fixed.
    pub fn sanitized(mut self) -> Self {
        self.particle_count = self
            .particle_count
            .clamp(MIN_PARTICLE_COUNT, MAX_PARTICLE_COUNT);
        self.drop_height = if self.drop_height.is_finite() {
            self.drop_height.clamp(MIN_DROP_HEIGHT, MAX_DROP_HEIGHT)
        } else {
            DEFAULT_DROP_HEIGHT
        };
        self.material = sanitize_material(self.material);
        self
    }

    /// Non-panicking counterpart of [`ParticleMaterial::validate`] plus count/height checks.
    pub fn is_valid(&self) -> bool {
        (MIN_PARTICLE_COUNT..=MAX_PARTICLE_COUNT).contains(&self.particle_count)
            && self.drop_height.is_finite()
            && (MIN_DROP_HEIGHT..=MAX_DROP_HEIGHT).contains(&self.drop_height)
            && material_is_valid(&self.material)
    }
}

impl Default for SimulationConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        fallback
    }
}

/// Clamps every field to a safe range and repairs dependent invariants without panicking.
///
/// Non-finite values fall back to the dry-soil preset. `dynamic_friction` never exceeds
/// `static_friction`. While the bond-forming modulus/tensile pair is positive, compressive
/// and shear strength are raised to positive minimums; reducing either bond driver to zero
/// first allows those strengths to reach zero as well.
pub fn sanitize_material(material: ParticleMaterial) -> ParticleMaterial {
    let fallback = ParticleMaterial::DRY_SOIL;
    let mut safe = ParticleMaterial {
        density: finite_or(material.density, fallback.density).clamp(MIN_DENSITY, MAX_DENSITY),
        static_friction: finite_or(material.static_friction, fallback.static_friction)
            .clamp(0.0, MAX_FRICTION),
        dynamic_friction: finite_or(material.dynamic_friction, fallback.dynamic_friction)
            .clamp(0.0, MAX_FRICTION),
        restitution: finite_or(material.restitution, fallback.restitution).clamp(0.0, 1.0),
        cohesion: finite_or(material.cohesion, fallback.cohesion).clamp(0.0, MAX_COHESION),
        stiffness: finite_or(material.stiffness, fallback.stiffness)
            .clamp(MIN_STIFFNESS, MAX_STIFFNESS),
        damping: finite_or(material.damping, fallback.damping).clamp(0.0, 1.0),
        rolling_resistance: finite_or(material.rolling_resistance, fallback.rolling_resistance)
            .clamp(0.0, 1.0),
        linear_drag: finite_or(material.linear_drag, fallback.linear_drag)
            .clamp(0.0, MAX_LINEAR_DRAG),
        bond_modulus: finite_or(material.bond_modulus, fallback.bond_modulus)
            .clamp(0.0, MAX_BOND_MODULUS),
        bond_tensile_strength: finite_or(
            material.bond_tensile_strength,
            fallback.bond_tensile_strength,
        )
        .clamp(0.0, MAX_BOND_TENSILE),
        bond_compressive_strength: finite_or(
            material.bond_compressive_strength,
            fallback.bond_compressive_strength,
        )
        .clamp(0.0, MAX_BOND_COMPRESSIVE),
        bond_shear_strength: finite_or(material.bond_shear_strength, fallback.bond_shear_strength)
            .clamp(0.0, MAX_BOND_SHEAR),
        bond_damping: finite_or(material.bond_damping, fallback.bond_damping).clamp(0.0, 1.0),
    };
    safe.dynamic_friction = safe.dynamic_friction.min(safe.static_friction);
    if safe.bond_modulus > 0.0 && safe.bond_tensile_strength > 0.0 {
        safe.bond_compressive_strength = safe.bond_compressive_strength.max(MIN_BONDED_COMPRESSIVE);
        safe.bond_shear_strength = safe.bond_shear_strength.max(MIN_BONDED_SHEAR);
    }
    safe
}

/// Non-panicking mirror of the assertions in [`ParticleMaterial::validate`].
pub fn material_is_valid(material: &ParticleMaterial) -> bool {
    material.density.is_finite()
        && material.density > 0.0
        && material.stiffness.is_finite()
        && material.stiffness > 0.0
        && material.static_friction.is_finite()
        && material.static_friction >= 0.0
        && material.dynamic_friction.is_finite()
        && material.dynamic_friction >= 0.0
        && material.dynamic_friction <= material.static_friction
        && material.restitution.is_finite()
        && (0.0..=1.0).contains(&material.restitution)
        && material.cohesion.is_finite()
        && material.cohesion >= 0.0
        && material.damping.is_finite()
        && (0.0..=1.0).contains(&material.damping)
        && material.rolling_resistance.is_finite()
        && (0.0..=1.0).contains(&material.rolling_resistance)
        && material.linear_drag.is_finite()
        && material.linear_drag >= 0.0
        && material.bond_modulus.is_finite()
        && material.bond_modulus >= 0.0
        && material.bond_tensile_strength.is_finite()
        && material.bond_tensile_strength >= 0.0
        && material.bond_compressive_strength.is_finite()
        && material.bond_compressive_strength >= 0.0
        && material.bond_shear_strength.is_finite()
        && material.bond_shear_strength >= 0.0
        && material.bond_damping.is_finite()
        && (0.0..=1.0).contains(&material.bond_damping)
        && (!material.forms_bonds()
            || (material.bond_compressive_strength > 0.0 && material.bond_shear_strength > 0.0))
}

/// What a pointer click did. The application only needs to rebuild the particle scene when
/// `restart_requested` is set; it should then call [`EditorState::note_scene_built`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EditorOutcome {
    /// A setting or material value changed.
    pub changed: bool,
    /// The RESTART button was activated.
    pub restart_requested: bool,
}

/// Complete editable state of the in-window editor.
#[derive(Clone, Debug)]
pub struct EditorState {
    desired: SimulationConfig,
    applied: SimulationConfig,
    preset: SoilPreset,
    display_mode: ParticleDisplayMode,
    pointer: Option<(f32, f32)>,
    scroll: f32,
    collapsed: bool,
    slide_from: f32,
    slide_started: Option<Instant>,
    cpu_active: bool,
    emission_progress: Option<(usize, usize)>,
}

impl Default for EditorState {
    fn default() -> Self {
        Self {
            desired: SimulationConfig::DEFAULT,
            applied: SimulationConfig::DEFAULT,
            preset: SoilPreset::DrySoil,
            display_mode: ParticleDisplayMode::Soil,
            pointer: None,
            scroll: 0.0,
            collapsed: false,
            slide_from: 0.0,
            slide_started: None,
            cpu_active: false,
            emission_progress: None,
        }
    }
}

impl EditorState {
    fn panel_offset(&self) -> f32 {
        let target = if self.collapsed {
            -(PANEL_X + PANEL_WIDTH)
        } else {
            0.0
        };
        let t = self
            .slide_started
            .map_or(1.0, |start| (start.elapsed().as_secs_f32() / 0.22).min(1.0));
        self.slide_from + (target - self.slide_from) * t * t * (3.0 - 2.0 * t)
    }

    fn toggle_left(&self, viewport_width: f32) -> f32 {
        (PANEL_X + PANEL_WIDTH + self.panel_offset()).clamp(0.0, (viewport_width - 28.0).max(0.0))
    }

    /// Staged configuration. This is what the application passes to `ParticleDemo::cpu/gpu`
    /// when it (re)builds a scene.
    pub fn config(&self) -> SimulationConfig {
        self.desired
    }

    /// Configuration that produced the currently displayed particle scene.
    pub fn applied_config(&self) -> SimulationConfig {
        self.applied
    }

    /// True when staged edits differ from the displayed scene.
    pub fn is_dirty(&self) -> bool {
        self.config() != self.applied_config()
    }

    /// Whether the next restart must rebuild the particle scene.
    pub fn display_mode(&self) -> ParticleDisplayMode {
        self.display_mode
    }

    /// Preset that seeded the current material (the material may have been edited since).
    pub fn preset(&self) -> SoilPreset {
        self.preset
    }

    /// Staged particle count.
    pub fn particle_count(&self) -> usize {
        self.desired.particle_count
    }

    /// Staged drop height in metres.
    pub fn drop_height(&self) -> f32 {
        self.desired.drop_height
    }

    /// True while the CPU particle backend is active (drives the performance warning).
    pub fn cpu_active(&self) -> bool {
        self.cpu_active
    }

    /// Called by the application whenever the active particle backend changes.
    pub fn set_emission_progress(&mut self, progress: Option<(usize, usize)>) {
        self.emission_progress = progress;
    }
    pub fn set_cpu_active(&mut self, active: bool) {
        self.cpu_active = active;
    }

    /// Called after a particle scene has been built from [`Self::config`].
    pub fn note_scene_built(&mut self) {
        self.applied = self.desired;
    }

    /// Display modes apply live and do not dirty the staged simulation settings.
    pub fn set_display_mode(&mut self, mode: ParticleDisplayMode) {
        self.display_mode = mode;
    }

    /// Selects a preset as the new starting material. Earlier custom edits are replaced.
    pub fn select_preset(&mut self, preset: SoilPreset) {
        self.preset = preset;
        self.desired.material = preset.material();
    }

    /// Adds or subtracts one step of a material property, keeping every invariant valid.
    ///
    /// `coarse` selects the larger Shift-click step. Values are clamped to the safe range
    /// recorded in the field specification; no input can make `validate()` panic.
    pub fn adjust_material(&mut self, field: MaterialField, direction: i32, coarse: bool) {
        if direction == 0 {
            return;
        }
        let spec = field.spec();
        let step = if coarse { spec.coarse_step } else { spec.step };
        let sign = if direction > 0 { 1.0 } else { -1.0 };
        let mut material = self.desired.material;
        let current = field.get(&material);
        let next = (current + sign * step).clamp(spec.min, spec.max);
        let factor = 10_f32.powi(spec.decimals as i32);
        field.set(&mut material, (next * factor).round() / factor);
        self.desired.material = sanitize_material(material);
    }

    /// Adds or subtracts one particle-count step (Shift uses four steps).
    pub fn adjust_particle_count(&mut self, direction: i32, coarse: bool) {
        if direction == 0 {
            return;
        }
        let steps = if coarse { 4 } else { 1 };
        let delta = PARTICLE_COUNT_STEP as isize * steps * if direction > 0 { 1 } else { -1 };
        let current = self.desired.particle_count as isize;
        self.desired.particle_count = current
            .saturating_add(delta)
            .clamp(MIN_PARTICLE_COUNT as isize, MAX_PARTICLE_COUNT as isize)
            as usize;
    }

    /// Adds or subtracts one drop-height step (Shift uses four steps; 0.25 m normally).
    pub fn adjust_drop_height(&mut self, direction: i32, coarse: bool) {
        if direction == 0 {
            return;
        }
        let step = if coarse {
            DROP_HEIGHT_STEP * 4.0
        } else {
            DROP_HEIGHT_STEP
        };
        let sign = if direction > 0 { 1.0 } else { -1.0 };
        let next = (self.desired.drop_height + sign * step).clamp(MIN_DROP_HEIGHT, MAX_DROP_HEIGHT);
        self.desired.drop_height = (next * 100.0).round() / 100.0;
    }

    /// Records the cursor position in physical pixels for hover highlighting.
    pub fn pointer_moved(&mut self, physical_x: f64, physical_y: f64, scale_factor: f64) {
        if !physical_x.is_finite() || !physical_y.is_finite() {
            self.pointer = None;
            return;
        }
        let scale = logical_scale(scale_factor);
        self.pointer = Some((physical_x as f32 / scale, physical_y as f32 / scale));
    }

    /// Forgets the pointer, clearing hover highlighting.
    pub fn pointer_left(&mut self) {
        self.pointer = None;
    }

    /// Handles a left-button press at a physical-pixel position and applies the hit control.
    ///
    /// `coarse` is the Shift-modified step for +/- buttons. The application should rebuild the
    /// scene when the returned outcome requests a restart.
    pub fn click(
        &mut self,
        physical_x: f64,
        physical_y: f64,
        width: u32,
        height: u32,
        scale_factor: f64,
        coarse: bool,
    ) -> EditorOutcome {
        if width == 0 || height == 0 || !physical_x.is_finite() || !physical_y.is_finite() {
            return EditorOutcome::default();
        }
        let layout = self.build_layout(width, height, scale_factor);
        let scale = layout.logical_scale;
        let x = physical_x as f32 / scale;
        let y = physical_y as f32 / scale;
        self.pointer = Some((x, y));
        let left = self.toggle_left(layout.viewport_width);
        if x >= left && x <= left + 28.0 && (PANEL_TOP..=PANEL_TOP + 40.0).contains(&y) {
            self.slide_from = self.panel_offset();
            self.collapsed = !self.collapsed;
            self.slide_started = Some(Instant::now());
            return EditorOutcome {
                changed: true,
                restart_requested: false,
            };
        }
        if self.collapsed {
            return EditorOutcome::default();
        }
        let Some(control) = layout.hit(x - self.panel_offset(), y) else {
            return EditorOutcome::default();
        };
        let before_config = self.desired;
        let before_mode = self.display_mode;
        let before_preset = self.preset;
        let mut restart_requested = false;
        match control {
            Control::DisplayMode(mode) => self.display_mode = mode,
            Control::Preset(preset) => self.select_preset(preset),
            Control::Parameter { field, direction } => {
                self.adjust_material(field, i32::from(direction), coarse);
            }
            Control::ParticleCount { direction } => {
                self.adjust_particle_count(i32::from(direction), coarse);
            }
            Control::DropHeight { direction } => {
                self.adjust_drop_height(i32::from(direction), coarse);
            }
            Control::Restart => restart_requested = true,
        }
        EditorOutcome {
            changed: self.desired != before_config
                || self.display_mode != before_mode
                || self.preset != before_preset,
            restart_requested,
        }
    }

    /// Scrolls the panel with the wheel when the cursor is over it. Positive `lines` is a
    /// wheel-up event. Returns whether the scroll offset changed.
    pub fn scroll_panel(
        &mut self,
        physical_x: f64,
        physical_y: f64,
        lines: f32,
        width: u32,
        height: u32,
        scale_factor: f64,
    ) -> bool {
        if width == 0
            || height == 0
            || !lines.is_finite()
            || lines == 0.0
            || !physical_x.is_finite()
            || !physical_y.is_finite()
        {
            return false;
        }
        let layout = self.build_layout(width, height, scale_factor);
        let scale = layout.logical_scale;
        let x = physical_x as f32 / scale;
        let y = physical_y as f32 / scale;
        if self.collapsed || !layout.pointer_over_panel(x - self.panel_offset(), y) {
            return false;
        }
        let max_scroll = layout.max_scroll();
        if max_scroll <= 0.0 {
            return false;
        }
        let next = (self.scroll - lines * SCROLL_LINES_TO_LOGICAL).clamp(0.0, max_scroll);
        let changed = (next - self.scroll).abs() > 1.0e-4;
        self.scroll = next;
        changed
    }

    /// Builds the overlay triangles for the current state in normalized device coordinates.
    ///
    /// Positions are derived from physical pixels (`width`, `height`) and the DPI scale; all
    /// colors are already linear because the HUD pipeline is an sRGB target without blending.
    pub fn vertices(&self, width: u32, height: u32, scale_factor: f64) -> Vec<UiVertex> {
        if width == 0 || height == 0 {
            return Vec::new();
        }
        let scale = logical_scale(scale_factor);
        let offset = self.panel_offset();
        let mut vertices = if offset <= -(PANEL_X + PANEL_WIDTH) {
            Vec::new()
        } else {
            self.panel_vertices(width, height, scale_factor)
        };
        for vertex in &mut vertices {
            vertex.position[0] += 2.0 * offset * scale / width as f32;
        }
        let left = self.toggle_left(width as f32 / scale);
        let palette = Palette::new();
        let hovered = self.pointer.is_some_and(|(x, y)| {
            x >= left && x <= left + 28.0 && (PANEL_TOP..=PANEL_TOP + 40.0).contains(&y)
        });
        draw_rect(
            &mut vertices,
            left,
            PANEL_TOP,
            left + 28.0,
            PANEL_TOP + 40.0,
            scale,
            width as f32,
            height as f32,
            palette.button_border,
        );
        draw_rect(
            &mut vertices,
            left + 1.0,
            PANEL_TOP + 1.0,
            left + 27.0,
            PANEL_TOP + 39.0,
            scale,
            width as f32,
            height as f32,
            if hovered {
                palette.button_hover
            } else {
                palette.button
            },
        );
        // Draw a chevron without depending on the bitmap font's character set.
        for row in 0..7 {
            let distance = (row as f32 - 3.0).abs();
            let x = left
                + if self.collapsed {
                    16.0 - distance * 2.0
                } else {
                    10.0 + distance * 2.0
                };
            let y = PANEL_TOP + 13.0 + row as f32 * 2.0;
            draw_rect(
                &mut vertices,
                x,
                y,
                x + 3.0,
                y + 2.0,
                scale,
                width as f32,
                height as f32,
                palette.button_text,
            );
        }
        vertices
    }

    fn panel_vertices(&self, width: u32, height: u32, scale_factor: f64) -> Vec<UiVertex> {
        if width == 0 || height == 0 {
            return Vec::new();
        }
        let layout = self.build_layout(width, height, scale_factor);
        let scale = layout.logical_scale;
        let physical_width = width as f32;
        let physical_height = height as f32;
        let mut vertices = Vec::new();
        if layout.viewport_width <= PANEL_X || layout.viewport_height <= PANEL_TOP {
            return vertices;
        }
        let palette = Palette::new();
        let panel_right = (PANEL_X + PANEL_WIDTH).min(layout.viewport_width);
        let panel_bottom =
            (PANEL_TOP + layout.content_height - layout.scroll).min(layout.viewport_bottom());
        if panel_bottom > PANEL_TOP && panel_right > PANEL_X {
            draw_rect(
                &mut vertices,
                PANEL_X,
                PANEL_TOP,
                panel_right,
                panel_bottom,
                scale,
                physical_width,
                physical_height,
                palette.panel,
            );
            // One-logical-pixel border strips.
            draw_rect(
                &mut vertices,
                PANEL_X,
                PANEL_TOP,
                panel_right,
                PANEL_TOP + 1.0,
                scale,
                physical_width,
                physical_height,
                palette.panel_border,
            );
            draw_rect(
                &mut vertices,
                PANEL_X,
                panel_bottom - 1.0,
                panel_right,
                panel_bottom,
                scale,
                physical_width,
                physical_height,
                palette.panel_border,
            );
            draw_rect(
                &mut vertices,
                PANEL_X,
                PANEL_TOP,
                PANEL_X + 1.0,
                panel_bottom,
                scale,
                physical_width,
                physical_height,
                palette.panel_border,
            );
            draw_rect(
                &mut vertices,
                panel_right - 1.0,
                PANEL_TOP,
                panel_right,
                panel_bottom,
                scale,
                physical_width,
                physical_height,
                palette.panel_border,
            );
        }
        for row in &layout.rows {
            if !layout.row_visible(row) {
                continue;
            }
            let top = row.top - layout.scroll;
            match &row.kind {
                RowKind::Text { text, role } => {
                    let y = top + (row.height - GLYPH_HEIGHT) * 0.5;
                    draw_text(
                        &mut vertices,
                        text,
                        CONTENT_LEFT,
                        y,
                        scale,
                        physical_width,
                        physical_height,
                        role_color(*role, &palette),
                    );
                }
                RowKind::Display { buttons } => {
                    draw_label(
                        &mut vertices,
                        "DISPLAY",
                        top,
                        row.height,
                        scale,
                        physical_width,
                        physical_height,
                        palette.label,
                    );
                    draw_buttons(
                        &mut vertices,
                        buttons,
                        layout.scroll,
                        self.pointer,
                        scale,
                        physical_width,
                        physical_height,
                        &palette,
                    );
                }
                RowKind::LabelValue {
                    label,
                    value,
                    buttons,
                } => {
                    draw_label(
                        &mut vertices,
                        label,
                        top,
                        row.height,
                        scale,
                        physical_width,
                        physical_height,
                        palette.label,
                    );
                    let y = top + (row.height - GLYPH_HEIGHT) * 0.5;
                    let value_x = VALUE_RIGHT - text_width(value, GLYPH_PIXEL);
                    draw_text(
                        &mut vertices,
                        value,
                        value_x,
                        y,
                        scale,
                        physical_width,
                        physical_height,
                        palette.value,
                    );
                    draw_buttons(
                        &mut vertices,
                        buttons,
                        layout.scroll,
                        self.pointer,
                        scale,
                        physical_width,
                        physical_height,
                        &palette,
                    );
                }
                RowKind::Presets { buttons } => {
                    draw_buttons(
                        &mut vertices,
                        buttons,
                        layout.scroll,
                        self.pointer,
                        scale,
                        physical_width,
                        physical_height,
                        &palette,
                    );
                }
                RowKind::Restart {
                    button,
                    status,
                    status_role,
                } => {
                    draw_button(
                        &mut vertices,
                        button,
                        layout.scroll,
                        self.pointer,
                        scale,
                        physical_width,
                        physical_height,
                        &palette,
                    );
                    let y = top + (row.height - GLYPH_HEIGHT) * 0.5;
                    draw_text(
                        &mut vertices,
                        status,
                        button.rect.x1 + 12.0,
                        y,
                        scale,
                        physical_width,
                        physical_height,
                        role_color(*status_role, &palette),
                    );
                }
            }
        }
        vertices
    }

    fn build_layout(&self, width: u32, height: u32, scale_factor: f64) -> PanelLayout {
        let logical_scale = logical_scale(scale_factor);
        let viewport_width = width as f32 / logical_scale;
        let viewport_height = height as f32 / logical_scale;
        let mut rows: Vec<Row> = Vec::new();
        let mut y = PANEL_TOP + PANEL_PADDING_TOP;

        push_row(
            &mut rows,
            &mut y,
            26.0,
            RowKind::Text {
                text: "SOIL + SIMULATION EDITOR".to_owned(),
                role: TextRole::Title,
            },
        );

        // View mode: three live toggles on the right half of the row.
        {
            let row_height = 24.0;
            let button_height = 18.0;
            let button_top = y + (row_height - button_height) * 0.5;
            let mut buttons = Vec::with_capacity(3);
            let mut x = CONTENT_RIGHT;
            for mode in ParticleDisplayMode::ALL.into_iter().rev() {
                let label = format!(
                    "{} {}",
                    mode.shortcut_key(),
                    mode.label().to_ascii_uppercase()
                );
                let button_width = text_width(&label, GLYPH_PIXEL) + 14.0;
                x -= button_width;
                buttons.push(Button {
                    rect: Rect::new(x, button_top, x + button_width, button_top + button_height),
                    label,
                    control: Control::DisplayMode(mode),
                    style: if mode == self.display_mode {
                        ButtonStyle::Selected
                    } else {
                        ButtonStyle::Normal
                    },
                });
                x -= 4.0;
            }
            buttons.reverse();
            push_row(&mut rows, &mut y, row_height, RowKind::Display { buttons });
        }

        // Particle count.
        {
            let button_top = y + (ROW_HEIGHT - STEP_BUTTON_HEIGHT) * 0.5;
            let buttons = step_buttons(
                button_top,
                Control::ParticleCount { direction: -1 },
                Control::ParticleCount { direction: 1 },
            );
            push_row(
                &mut rows,
                &mut y,
                ROW_HEIGHT,
                RowKind::LabelValue {
                    label: "PARTICLES",
                    value: self
                        .emission_progress
                        .filter(|_| self.desired.particle_count == self.applied.particle_count)
                        .map_or_else(
                            || format!("{} GRAINS", self.desired.particle_count),
                            |(active, total)| format!("{active}/{total}"),
                        ),
                    buttons,
                },
            );
            if self.cpu_active {
                let warning = if self.desired.particle_count > CPU_COUNT_WARNING_THRESHOLD {
                    "CPU WARNING: HIGH COUNT IS SLOW"
                } else {
                    "CPU MODE IS SLOWER THAN GPU"
                };
                push_row(
                    &mut rows,
                    &mut y,
                    16.0,
                    RowKind::Text {
                        text: warning.to_owned(),
                        role: TextRole::Warning,
                    },
                );
            }
        }

        // Drop / spawn height.
        {
            let button_top = y + (ROW_HEIGHT - STEP_BUTTON_HEIGHT) * 0.5;
            let buttons = step_buttons(
                button_top,
                Control::DropHeight { direction: -1 },
                Control::DropHeight { direction: 1 },
            );
            push_row(
                &mut rows,
                &mut y,
                ROW_HEIGHT,
                RowKind::LabelValue {
                    label: "DROP HEIGHT",
                    value: format!("{:.2} M", self.desired.drop_height),
                    buttons,
                },
            );
        }

        // Restart / apply button with a staged-changes indicator.
        {
            let row_height = 26.0;
            let button_height = 20.0;
            let button_top = y + (row_height - button_height) * 0.5;
            let button_width = text_width("RESTART [R]", GLYPH_PIXEL) + 16.0;
            let button = Button {
                rect: Rect::new(
                    CONTENT_LEFT,
                    button_top,
                    CONTENT_LEFT + button_width,
                    button_top + button_height,
                ),
                label: "RESTART [R]".to_owned(),
                control: Control::Restart,
                style: ButtonStyle::Primary,
            };
            let (status, status_role) = if self.is_dirty() {
                ("STAGED: PRESS RESTART", TextRole::Dirty)
            } else {
                ("SCENE IS UP TO DATE", TextRole::Clean)
            };
            push_row(
                &mut rows,
                &mut y,
                row_height,
                RowKind::Restart {
                    button,
                    status: status.to_owned(),
                    status_role,
                },
            );
        }

        push_row(
            &mut rows,
            &mut y,
            20.0,
            RowKind::Text {
                text: "SOIL MATERIAL - CHOOSE PRESET".to_owned(),
                role: TextRole::Accent,
            },
        );

        // Presets: four adjacent buttons stretched to the content width.
        {
            let row_height = 24.0;
            let button_height = 18.0;
            let button_top = y + (row_height - button_height) * 0.5;
            let labels: Vec<String> = SoilPreset::ALL
                .iter()
                .map(|preset| preset.name().to_ascii_uppercase())
                .collect();
            let gap = 6.0;
            let natural_widths: Vec<f32> = labels
                .iter()
                .map(|label| text_width(label, GLYPH_PIXEL) + 12.0)
                .collect();
            let natural_total: f32 =
                natural_widths.iter().sum::<f32>() + gap * (labels.len() - 1) as f32;
            let extra = ((CONTENT_WIDTH - natural_total) / labels.len() as f32)
                .max(0.0)
                .floor();
            let mut x = CONTENT_LEFT;
            let mut buttons = Vec::with_capacity(labels.len());
            for ((preset, label), natural_width) in
                SoilPreset::ALL.into_iter().zip(labels).zip(natural_widths)
            {
                let button_width = natural_width + extra;
                buttons.push(Button {
                    rect: Rect::new(x, button_top, x + button_width, button_top + button_height),
                    label,
                    control: Control::Preset(preset),
                    style: if preset == self.preset {
                        ButtonStyle::Selected
                    } else {
                        ButtonStyle::Normal
                    },
                });
                x += button_width + gap;
            }
            push_row(&mut rows, &mut y, row_height, RowKind::Presets { buttons });
        }

        // Every physical material property, one row each.
        for field in MaterialField::ALL {
            let button_top = y + (ROW_HEIGHT - STEP_BUTTON_HEIGHT) * 0.5;
            let buttons = step_buttons(
                button_top,
                Control::Parameter {
                    field,
                    direction: -1,
                },
                Control::Parameter {
                    field,
                    direction: 1,
                },
            );
            push_row(
                &mut rows,
                &mut y,
                ROW_HEIGHT,
                RowKind::LabelValue {
                    label: field.label(),
                    value: field.format_value(&self.desired.material),
                    buttons,
                },
            );
        }

        push_row(
            &mut rows,
            &mut y,
            16.0,
            RowKind::Text {
                text: "1 SOIL  2 SPHERES  3 SOIL+SPHERES".to_owned(),
                role: TextRole::Hint,
            },
        );
        push_row(
            &mut rows,
            &mut y,
            16.0,
            RowKind::Text {
                text: "R RESTART | SHIFT+CLICK = COARSE".to_owned(),
                role: TextRole::Hint,
            },
        );
        push_row(
            &mut rows,
            &mut y,
            16.0,
            RowKind::Text {
                text: "C CAB/FOLLOW | ARROWS CAMERA".to_owned(),
                role: TextRole::Hint,
            },
        );

        let content_height = y + PANEL_PADDING_BOTTOM - PANEL_TOP;
        let available = (viewport_height - PANEL_BOTTOM_MARGIN - PANEL_TOP).max(0.0);
        let max_scroll = (content_height - available).max(0.0);
        let scroll = self.scroll.clamp(0.0, max_scroll);
        PanelLayout {
            rows,
            content_height,
            scroll,
            viewport_width,
            viewport_height,
            logical_scale,
        }
    }
}

// --- Layout ---------------------------------------------------------------------------------

const PANEL_X: f32 = 12.0;
/// The panel starts below the top-left FPS readout.
const PANEL_TOP: f32 = 44.0;
const PANEL_WIDTH: f32 = 476.0;
const PANEL_PADDING_X: f32 = 12.0;
const PANEL_PADDING_TOP: f32 = 10.0;
const PANEL_PADDING_BOTTOM: f32 = 10.0;
const PANEL_BOTTOM_MARGIN: f32 = 105.0;
const CONTENT_LEFT: f32 = PANEL_X + PANEL_PADDING_X;
const CONTENT_RIGHT: f32 = PANEL_X + PANEL_WIDTH - PANEL_PADDING_X;
const CONTENT_WIDTH: f32 = CONTENT_RIGHT - CONTENT_LEFT;
/// Right edge of the right-aligned value column, leaving room for the +/- buttons.
const VALUE_RIGHT: f32 = CONTENT_RIGHT - 76.0;
const MINUS_X: f32 = CONTENT_RIGHT - 68.0;
const PLUS_X: f32 = CONTENT_RIGHT - 32.0;
const STEP_BUTTON_WIDTH: f32 = 32.0;
const STEP_BUTTON_HEIGHT: f32 = 16.0;
const ROW_HEIGHT: f32 = 20.0;
const GLYPH_PIXEL: f32 = 2.0;
const GLYPH_HEIGHT: f32 = 7.0 * GLYPH_PIXEL;
const SCROLL_LINES_TO_LOGICAL: f32 = 24.0;
// Keep the panel clear of the FPS readout anchored in the top-left corner.
const _: () = assert!(PANEL_TOP >= 38.0);

fn logical_scale(scale_factor: f64) -> f32 {
    let scale = scale_factor as f32;
    if scale.is_finite() {
        scale.max(0.5)
    } else {
        1.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Control {
    DisplayMode(ParticleDisplayMode),
    Preset(SoilPreset),
    Parameter { field: MaterialField, direction: i8 },
    ParticleCount { direction: i8 },
    DropHeight { direction: i8 },
    Restart,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ButtonStyle {
    Normal,
    Selected,
    Primary,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Rect {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
}

impl Rect {
    const fn new(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        Self { x0, y0, x1, y1 }
    }

    fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.x0 && x <= self.x1 && y >= self.y0 && y <= self.y1
    }

    fn shifted(&self, dy: f32) -> Self {
        Self {
            y0: self.y0 + dy,
            y1: self.y1 + dy,
            ..*self
        }
    }
}

#[derive(Clone, Debug)]
struct Button {
    rect: Rect,
    label: String,
    control: Control,
    style: ButtonStyle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TextRole {
    Title,
    Hint,
    Accent,
    Warning,
    Clean,
    Dirty,
}

#[derive(Clone, Debug)]
enum RowKind {
    Text {
        text: String,
        role: TextRole,
    },
    Display {
        buttons: Vec<Button>,
    },
    LabelValue {
        label: &'static str,
        value: String,
        buttons: Vec<Button>,
    },
    Presets {
        buttons: Vec<Button>,
    },
    Restart {
        button: Button,
        status: String,
        status_role: TextRole,
    },
}

#[derive(Clone, Debug)]
struct Row {
    top: f32,
    height: f32,
    kind: RowKind,
}

impl Row {
    fn buttons(&self) -> &[Button] {
        match &self.kind {
            RowKind::Display { buttons } | RowKind::Presets { buttons } => buttons,
            RowKind::LabelValue { buttons, .. } => buttons,
            RowKind::Restart { button, .. } => std::slice::from_ref(button),
            RowKind::Text { .. } => &[],
        }
    }
}

fn push_row(rows: &mut Vec<Row>, y: &mut f32, height: f32, kind: RowKind) {
    rows.push(Row {
        top: *y,
        height,
        kind,
    });
    *y += height;
}

fn step_buttons(button_top: f32, minus: Control, plus: Control) -> Vec<Button> {
    vec![
        Button {
            rect: Rect::new(
                MINUS_X,
                button_top,
                MINUS_X + STEP_BUTTON_WIDTH,
                button_top + STEP_BUTTON_HEIGHT,
            ),
            label: "-".to_owned(),
            control: minus,
            style: ButtonStyle::Normal,
        },
        Button {
            rect: Rect::new(
                PLUS_X,
                button_top,
                PLUS_X + STEP_BUTTON_WIDTH,
                button_top + STEP_BUTTON_HEIGHT,
            ),
            label: "+".to_owned(),
            control: plus,
            style: ButtonStyle::Normal,
        },
    ]
}

#[derive(Clone, Debug)]
struct PanelLayout {
    rows: Vec<Row>,
    content_height: f32,
    scroll: f32,
    viewport_width: f32,
    viewport_height: f32,
    logical_scale: f32,
}

impl PanelLayout {
    fn viewport_bottom(&self) -> f32 {
        (self.viewport_height - PANEL_BOTTOM_MARGIN).max(PANEL_TOP)
    }

    fn max_scroll(&self) -> f32 {
        (self.content_height - (self.viewport_bottom() - PANEL_TOP)).max(0.0)
    }

    fn row_visible(&self, row: &Row) -> bool {
        if self.viewport_width <= PANEL_X || self.viewport_height <= PANEL_TOP {
            return false;
        }
        let top = row.top - self.scroll;
        let bottom = top + row.height;
        top >= PANEL_TOP - 0.01 && bottom <= self.viewport_bottom() + 0.01
    }

    fn hit(&self, x: f32, y: f32) -> Option<Control> {
        if x < PANEL_X || x > self.viewport_width || y < PANEL_TOP || y > self.viewport_bottom() {
            return None;
        }
        for row in &self.rows {
            if !self.row_visible(row) {
                continue;
            }
            for button in row.buttons() {
                if button.rect.x1 > self.viewport_width + 0.01 {
                    continue;
                }
                if button.rect.shifted(-self.scroll).contains(x, y) {
                    return Some(button.control);
                }
            }
        }
        None
    }

    fn pointer_over_panel(&self, x: f32, y: f32) -> bool {
        if self.viewport_width <= PANEL_X || self.viewport_height <= PANEL_TOP {
            return false;
        }
        let panel_right = (PANEL_X + PANEL_WIDTH).min(self.viewport_width);
        let panel_bottom =
            (PANEL_TOP + self.content_height - self.scroll).min(self.viewport_bottom());
        x >= PANEL_X && x <= panel_right && y >= PANEL_TOP && y <= panel_bottom
    }
}

// --- Colors and drawing ---------------------------------------------------------------------

struct Palette {
    panel: [f32; 4],
    panel_border: [f32; 4],
    title: [f32; 4],
    label: [f32; 4],
    value: [f32; 4],
    hint: [f32; 4],
    accent: [f32; 4],
    warning: [f32; 4],
    clean: [f32; 4],
    dirty: [f32; 4],
    button: [f32; 4],
    button_hover: [f32; 4],
    button_border: [f32; 4],
    button_text: [f32; 4],
    selected: [f32; 4],
    selected_hover: [f32; 4],
    primary: [f32; 4],
    primary_hover: [f32; 4],
}

impl Palette {
    fn new() -> Self {
        let linear = srgb_rgb_to_linear_alpha;
        Self {
            panel: linear([0x15, 0x1B, 0x22]),
            panel_border: linear([0x3B, 0x4C, 0x60]),
            title: linear([0xF2, 0xF6, 0xFA]),
            label: linear([0xD3, 0xDD, 0xE8]),
            value: linear([0xFF, 0xE6, 0x9C]),
            hint: linear([0x93, 0xA6, 0xBA]),
            accent: linear([0x8F, 0xC7, 0xF5]),
            warning: linear([0xFF, 0xB4, 0x5C]),
            clean: linear([0x8F, 0xD6, 0xA2]),
            dirty: linear([0xFF, 0xD1, 0x66]),
            button: linear([0x27, 0x32, 0x40]),
            button_hover: linear([0x36, 0x46, 0x59]),
            button_border: linear([0x53, 0x66, 0x7C]),
            button_text: linear([0xEC, 0xF2, 0xF8]),
            selected: linear([0x2F, 0x64, 0xA8]),
            selected_hover: linear([0x3B, 0x79, 0xC4]),
            primary: linear([0x2C, 0x6B, 0x4B]),
            primary_hover: linear([0x38, 0x85, 0x5E]),
        }
    }
}

fn srgb_channel_to_linear(channel: u8) -> f32 {
    let encoded = f32::from(channel) / 255.0;
    if encoded <= 0.040_45 {
        encoded / 12.92
    } else {
        ((encoded + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb_rgb_to_linear_alpha(rgb: [u8; 3]) -> [f32; 4] {
    [
        srgb_channel_to_linear(rgb[0]),
        srgb_channel_to_linear(rgb[1]),
        srgb_channel_to_linear(rgb[2]),
        1.0,
    ]
}

fn role_color(role: TextRole, palette: &Palette) -> [f32; 4] {
    match role {
        TextRole::Title => palette.title,
        TextRole::Hint => palette.hint,
        TextRole::Accent => palette.accent,
        TextRole::Warning => palette.warning,
        TextRole::Clean => palette.clean,
        TextRole::Dirty => palette.dirty,
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_rect(
    vertices: &mut Vec<UiVertex>,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    scale: f32,
    physical_width: f32,
    physical_height: f32,
    color: [f32; 4],
) {
    append_rectangle(
        vertices,
        x0 * scale,
        y0 * scale,
        x1 * scale,
        y1 * scale,
        physical_width,
        physical_height,
        color,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_text(
    vertices: &mut Vec<UiVertex>,
    text: &str,
    x: f32,
    y: f32,
    scale: f32,
    physical_width: f32,
    physical_height: f32,
    color: [f32; 4],
) {
    append_text(
        vertices,
        text,
        x * scale,
        y * scale,
        GLYPH_PIXEL * scale,
        physical_width,
        physical_height,
        color,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_label(
    vertices: &mut Vec<UiVertex>,
    label: &str,
    row_top: f32,
    row_height: f32,
    scale: f32,
    physical_width: f32,
    physical_height: f32,
    color: [f32; 4],
) {
    let y = row_top + (row_height - GLYPH_HEIGHT) * 0.5;
    draw_text(
        vertices,
        label,
        CONTENT_LEFT,
        y,
        scale,
        physical_width,
        physical_height,
        color,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_button(
    vertices: &mut Vec<UiVertex>,
    button: &Button,
    scroll: f32,
    pointer: Option<(f32, f32)>,
    scale: f32,
    physical_width: f32,
    physical_height: f32,
    palette: &Palette,
) {
    let rect = button.rect.shifted(-scroll);
    let hovered = pointer.is_some_and(|(x, y)| rect.contains(x, y));
    let (background, foreground) = match button.style {
        ButtonStyle::Normal => (
            if hovered {
                palette.button_hover
            } else {
                palette.button
            },
            palette.button_text,
        ),
        ButtonStyle::Selected => (
            if hovered {
                palette.selected_hover
            } else {
                palette.selected
            },
            palette.title,
        ),
        ButtonStyle::Primary => (
            if hovered {
                palette.primary_hover
            } else {
                palette.primary
            },
            palette.title,
        ),
    };
    draw_rect(
        vertices,
        rect.x0,
        rect.y0,
        rect.x1,
        rect.y1,
        scale,
        physical_width,
        physical_height,
        background,
    );
    // A one-logical-pixel outline makes adjacent controls distinguishable without blending.
    draw_rect(
        vertices,
        rect.x0,
        rect.y0,
        rect.x1,
        rect.y0 + 1.0,
        scale,
        physical_width,
        physical_height,
        palette.button_border,
    );
    draw_rect(
        vertices,
        rect.x0,
        rect.y1 - 1.0,
        rect.x1,
        rect.y1,
        scale,
        physical_width,
        physical_height,
        palette.button_border,
    );
    draw_rect(
        vertices,
        rect.x0,
        rect.y0,
        rect.x0 + 1.0,
        rect.y1,
        scale,
        physical_width,
        physical_height,
        palette.button_border,
    );
    draw_rect(
        vertices,
        rect.x1 - 1.0,
        rect.y0,
        rect.x1,
        rect.y1,
        scale,
        physical_width,
        physical_height,
        palette.button_border,
    );
    let label_width = text_width(&button.label, GLYPH_PIXEL);
    let text_x = (rect.x0 + rect.x1 - label_width) * 0.5;
    let text_y = rect.y0 + (rect.y1 - rect.y0 - GLYPH_HEIGHT) * 0.5;
    draw_text(
        vertices,
        &button.label,
        text_x,
        text_y,
        scale,
        physical_width,
        physical_height,
        foreground,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_buttons(
    vertices: &mut Vec<UiVertex>,
    buttons: &[Button],
    scroll: f32,
    pointer: Option<(f32, f32)>,
    scale: f32,
    physical_width: f32,
    physical_height: f32,
    palette: &Palette,
) {
    for button in buttons {
        draw_button(
            vertices,
            button,
            scroll,
            pointer,
            scale,
            physical_width,
            physical_height,
            palette,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn button_center_logical(
        state: &EditorState,
        width: u32,
        height: u32,
        scale_factor: f64,
        wanted: Control,
    ) -> (f32, f32) {
        let layout = state.build_layout(width, height, scale_factor);
        for row in &layout.rows {
            if !layout.row_visible(row) {
                continue;
            }
            for button in row.buttons() {
                if button.control == wanted {
                    let rect = button.rect.shifted(-layout.scroll);
                    return ((rect.x0 + rect.x1) * 0.5, (rect.y0 + rect.y1) * 0.5);
                }
            }
        }
        panic!("control {wanted:?} is not visible in the panel");
    }

    fn click_control(state: &mut EditorState, control: Control, coarse: bool) -> EditorOutcome {
        let (x, y) = button_center_logical(state, 1280, 720, 1.0, control);
        state.click(x as f64, y as f64, 1280, 720, 1.0, coarse)
    }

    fn parameter(field: MaterialField, direction: i8) -> Control {
        Control::Parameter { field, direction }
    }

    fn differing_fields(before: &ParticleMaterial, after: &ParticleMaterial) -> Vec<MaterialField> {
        MaterialField::ALL
            .into_iter()
            .filter(|field| field.get(before) != field.get(after))
            .collect()
    }

    #[test]
    fn default_editor_matches_the_documented_start_state() {
        let state = EditorState::default();
        assert_eq!(state.display_mode(), ParticleDisplayMode::Soil);
        assert_eq!(state.preset(), SoilPreset::DrySoil);
        let config = state.config();
        assert_eq!(config, SimulationConfig::DEFAULT);
        assert_eq!(config.particle_count, 2_048);
        assert_eq!(config.particle_count, DEFAULT_PARTICLE_COUNT);
        assert_eq!(config.material, ParticleMaterial::DRY_SOIL);
        assert_eq!(config.drop_height, 0.5);
        assert_eq!(state.particle_count(), 2_048);
        assert_eq!(state.drop_height(), 0.5);
        assert_eq!(state.applied_config(), config);
        assert!(!state.is_dirty());
        assert!(!state.cpu_active());
        config.material.validate();
        assert!(config.is_valid());
    }

    #[test]
    fn simulation_config_sanitizer_repairs_every_invariant() {
        let broken = SimulationConfig {
            particle_count: usize::MAX,
            drop_height: f32::NAN,
            material: ParticleMaterial {
                density: f32::NAN,
                static_friction: f32::NAN,
                dynamic_friction: f32::INFINITY,
                restitution: 4.0,
                cohesion: -5.0,
                stiffness: 0.0,
                damping: 2.0,
                rolling_resistance: -1.0,
                linear_drag: f32::NAN,
                bond_modulus: f32::INFINITY,
                bond_tensile_strength: -10.0,
                bond_compressive_strength: f32::NAN,
                bond_shear_strength: 0.0,
                bond_damping: 5.0,
            },
        };
        assert!(!broken.is_valid());
        let fixed = broken.sanitized();
        assert_eq!(fixed.particle_count, MAX_PARTICLE_COUNT);
        assert_eq!(fixed.drop_height, DEFAULT_DROP_HEIGHT);
        assert!(fixed.is_valid());
        fixed.material.validate();
        assert!(fixed.material.dynamic_friction <= fixed.material.static_friction);

        let too_small = SimulationConfig {
            particle_count: 1,
            drop_height: -3.0,
            material: ParticleMaterial {
                density: 0.0,
                static_friction: -1.0,
                dynamic_friction: 0.5,
                restitution: -0.5,
                cohesion: -1.0,
                stiffness: 10.0,
                damping: -0.1,
                rolling_resistance: 2.0,
                linear_drag: -1.0,
                bond_modulus: -1.0,
                bond_tensile_strength: -1.0,
                bond_compressive_strength: -1.0,
                bond_shear_strength: -1.0,
                bond_damping: -1.0,
            },
        };
        let fixed = too_small.sanitized();
        assert_eq!(fixed.particle_count, MIN_PARTICLE_COUNT);
        assert_eq!(fixed.drop_height, MIN_DROP_HEIGHT);
        assert!(fixed.is_valid());
        fixed.material.validate();
        assert_eq!(fixed.material.density, MIN_DENSITY);
        assert_eq!(fixed.material.stiffness, MIN_STIFFNESS);
        assert_eq!(fixed.material.static_friction, 0.0);
        assert_eq!(fixed.material.dynamic_friction, 0.0);
        assert_eq!(fixed.material.restitution, 0.0);
        assert_eq!(fixed.material.cohesion, 0.0);
        assert_eq!(fixed.material.damping, 0.0);
        assert_eq!(fixed.material.rolling_resistance, 1.0);
        assert_eq!(fixed.material.linear_drag, 0.0);
        assert_eq!(fixed.material.bond_modulus, 0.0);
        assert_eq!(fixed.material.bond_damping, 0.0);

        let too_large = SimulationConfig {
            particle_count: MAX_PARTICLE_COUNT + 1,
            drop_height: 99.0,
            material: ParticleMaterial {
                density: 1.0e9,
                stiffness: 1.0e12,
                static_friction: 9.0,
                dynamic_friction: 9.0,
                restitution: 1.1,
                cohesion: 1.0e9,
                damping: 1.1,
                rolling_resistance: 1.1,
                linear_drag: 1.0e6,
                bond_modulus: 1.0e12,
                bond_tensile_strength: 1.0e12,
                bond_compressive_strength: 1.0e12,
                bond_shear_strength: 1.0e12,
                bond_damping: 1.1,
            },
        };
        let fixed = too_large.sanitized();
        assert_eq!(fixed.particle_count, MAX_PARTICLE_COUNT);
        assert_eq!(fixed.drop_height, MAX_DROP_HEIGHT);
        assert!(fixed.is_valid());
        fixed.material.validate();
        assert_eq!(fixed.material.density, MAX_DENSITY);
        assert_eq!(fixed.material.stiffness, MAX_STIFFNESS);
        assert_eq!(fixed.material.static_friction, MAX_FRICTION);
        assert_eq!(fixed.material.dynamic_friction, MAX_FRICTION);
        assert_eq!(fixed.material.restitution, 1.0);
        assert_eq!(fixed.material.damping, 1.0);
        assert_eq!(fixed.material.rolling_resistance, 1.0);
        assert_eq!(fixed.material.bond_damping, 1.0);

        // A material with bond drivers but zero strengths is repaired, not rejected.
        let zero_strength = ParticleMaterial {
            bond_modulus: ParticleMaterial::DRY_SOIL.bond_modulus,
            bond_tensile_strength: ParticleMaterial::DRY_SOIL.bond_tensile_strength,
            bond_compressive_strength: 0.0,
            bond_shear_strength: 0.0,
            ..ParticleMaterial::DRY_SOIL
        };
        assert!(!material_is_valid(&zero_strength));
        let repaired = sanitize_material(zero_strength);
        assert!(material_is_valid(&repaired));
        repaired.validate();
        assert!(repaired.bond_compressive_strength >= MIN_BONDED_COMPRESSIVE);
        assert!(repaired.bond_shear_strength >= MIN_BONDED_SHEAR);
    }

    #[test]
    fn every_material_field_is_exposed_and_adjustable_by_one_step() {
        assert_eq!(MaterialField::ALL.len(), 14);
        let mut seen_labels = Vec::new();
        for field in MaterialField::ALL {
            assert!(!field.label().is_empty());
            assert!(field
                .label()
                .chars()
                .all(|c| c.is_ascii_uppercase() || c == ' ' || c == '.' || c == '-'));
            assert!(!seen_labels.contains(&field.label()));
            seen_labels.push(field.label());
            for character in field.label().chars() {
                assert!(
                    crate::hud::glyph(character).is_some(),
                    "label {:?} uses a missing glyph {character:?}",
                    field.label()
                );
            }
            let value = field.format_value(&ParticleMaterial::DRY_SOIL);
            for character in value.chars() {
                assert!(
                    crate::hud::glyph(character).is_some(),
                    "value {value:?} uses a missing glyph {character:?}"
                );
            }

            let mut state = EditorState::default();
            let before_material = state.config().material;
            let before = field.get(&before_material);
            let spec = field.spec();
            let outcome = click_control(&mut state, parameter(field, 1), false);
            assert!(outcome.changed);
            assert!(!outcome.restart_requested);
            let after_material = state.config().material;
            assert_eq!(
                differing_fields(&before_material, &after_material),
                vec![field]
            );
            let expected = (before + spec.step).min(spec.max);
            let expected = if field == MaterialField::DynamicFriction {
                expected.min(after_material.static_friction)
            } else {
                expected
            };
            assert!(
                (field.get(&after_material) - expected).abs() < 1.0e-4,
                "{field:?}: {} != {expected}",
                field.get(&after_material)
            );
            assert!(state.config().is_valid());
            after_material.validate();
            assert!(state.is_dirty());
            assert_eq!(state.applied_config().material, before_material);
            state.note_scene_built();
            assert!(!state.is_dirty());
            assert_eq!(state.applied_config().material, after_material);

            let outcome = click_control(&mut state, parameter(field, -1), false);
            assert!(outcome.changed);
            let restored = state.config().material;
            assert!(
                (field.get(&restored) - before).abs() < 1.0e-4,
                "{field:?} did not return to {before}: {}",
                field.get(&restored)
            );
            assert!(state.config().is_valid());
            restored.validate();
        }
    }

    #[test]
    fn key_material_fields_show_a_readable_value_with_units() {
        let material = ParticleMaterial::DRY_SOIL;
        assert_eq!(MaterialField::Density.format_value(&material), "1600 KG/M3");
        assert_eq!(
            MaterialField::StaticFriction.format_value(&material),
            "0.85"
        );
        assert_eq!(
            MaterialField::DynamicFriction.format_value(&material),
            "0.65"
        );
        assert_eq!(MaterialField::Restitution.format_value(&material), "0.00");
        assert_eq!(MaterialField::Cohesion.format_value(&material), "600 PA");
        assert_eq!(
            MaterialField::Stiffness.format_value(&material),
            "36000 N/M"
        );
        assert_eq!(MaterialField::Damping.format_value(&material), "0.18");
        assert_eq!(
            MaterialField::RollingResistance.format_value(&material),
            "0.45"
        );
        assert_eq!(
            MaterialField::LinearDrag.format_value(&material),
            "0.02 1/S"
        );
        assert_eq!(
            MaterialField::BondModulus.format_value(&material),
            "1.00 MPA"
        );
        assert_eq!(
            MaterialField::BondTensileStrength.format_value(&material),
            "80.0 KPA"
        );
        assert_eq!(
            MaterialField::BondCompressiveStrength.format_value(&material),
            "320.0 KPA"
        );
        assert_eq!(
            MaterialField::BondShearStrength.format_value(&material),
            "55.0 KPA"
        );
        assert_eq!(MaterialField::BondDamping.format_value(&material), "0.20");
    }

    #[test]
    fn material_adjustments_clamp_to_safe_ranges_and_stay_valid() {
        for field in MaterialField::ALL {
            let mut state = EditorState::default();
            if field == MaterialField::DynamicFriction {
                // Dynamic friction is capped by static friction; raise the cap first so this
                // test can reach the dynamic upper bound without violating the invariant.
                for _ in 0..64 {
                    state.adjust_material(MaterialField::StaticFriction, 1, true);
                }
            }
            for _ in 0..2_000 {
                state.adjust_material(field, 1, true);
                assert!(state.config().is_valid());
            }
            let upper = state.config().material;
            let spec = field.spec();
            assert!(
                (field.get(&upper) - spec.max).abs() < 1.0e-3,
                "{field:?} upper clamp: {} != {}",
                field.get(&upper),
                spec.max
            );
            upper.validate();

            // Gravel starts with every bond property at zero, so the lower clamps can be
            // reached without the bond-forming minima interfering.
            state.select_preset(SoilPreset::Gravel);
            for _ in 0..2_000 {
                state.adjust_material(field, -1, true);
                assert!(state.config().is_valid());
            }
            let lower = state.config().material;
            assert!(
                (field.get(&lower) - spec.min).abs() < 1.0e-3,
                "{field:?} lower clamp: {} != {}",
                field.get(&lower),
                spec.min
            );
            lower.validate();
            assert!(state.is_dirty());

            // Zero-direction adjustments are no-ops.
            let before = state.config();
            state.adjust_material(field, 0, true);
            assert_eq!(state.config(), before);
        }
    }

    #[test]
    fn static_and_dynamic_friction_stay_ordered_while_editing() {
        let mut state = EditorState::default();
        // Lowering static friction below dynamic friction pulls dynamic friction down with it.
        for _ in 0..50 {
            state.adjust_material(MaterialField::StaticFriction, -1, true);
            let material = state.config().material;
            assert!(material.dynamic_friction <= material.static_friction);
            assert!(state.config().is_valid());
        }
        assert_eq!(state.config().material.static_friction, 0.0);
        assert_eq!(state.config().material.dynamic_friction, 0.0);
        // Raising dynamic friction never lets it overshoot static friction.
        for _ in 0..10 {
            state.adjust_material(MaterialField::StaticFriction, 1, true);
        }
        assert!((state.config().material.static_friction - MAX_FRICTION).abs() < 1.0e-5);
        for _ in 0..500 {
            state.adjust_material(MaterialField::DynamicFriction, 1, false);
            let material = state.config().material;
            assert!(material.dynamic_friction <= material.static_friction);
            assert!(state.config().is_valid());
        }
        assert!((state.config().material.dynamic_friction - MAX_FRICTION).abs() < 1.0e-5);
        state.config().material.validate();
    }

    #[test]
    fn enabling_bonds_restores_positive_strength_and_disabling_allows_zero() {
        let mut state = EditorState::default();
        state.select_preset(SoilPreset::Gravel);
        let gravel = state.config().material;
        assert!(!gravel.forms_bonds());
        assert_eq!(gravel.bond_compressive_strength, 0.0);
        assert_eq!(gravel.bond_shear_strength, 0.0);

        // Modulus alone does not form bonds while tensile strength is still zero.
        state.adjust_material(MaterialField::BondModulus, 1, true);
        assert_eq!(state.config().material.bond_modulus, 1_000_000.0);
        assert!(!state.config().material.forms_bonds());
        assert!(state.config().is_valid());
        state.adjust_material(MaterialField::BondModulus, -1, true);
        assert_eq!(state.config().material.bond_modulus, 0.0);

        // Tensile strength alone does not form bonds while the modulus is zero.
        state.adjust_material(MaterialField::BondTensileStrength, 1, true);
        assert_eq!(state.config().material.bond_tensile_strength, 100_000.0);
        assert!(!state.config().material.forms_bonds());
        assert_eq!(state.config().material.bond_compressive_strength, 0.0);
        assert!(state.config().is_valid());

        // Enabling the second bond driver repairs the zero strengths automatically.
        state.adjust_material(MaterialField::BondModulus, 1, true);
        let material = state.config().material;
        assert!(material.forms_bonds());
        assert!(material.bond_compressive_strength >= MIN_BONDED_COMPRESSIVE);
        assert!(material.bond_shear_strength >= MIN_BONDED_SHEAR);
        material.validate();
        assert!(state.config().is_valid());

        // While bonds are enabled the two strengths cannot be reduced to zero.
        for _ in 0..20 {
            state.adjust_material(MaterialField::BondCompressiveStrength, -1, true);
        }
        assert_eq!(
            state.config().material.bond_compressive_strength,
            MIN_BONDED_COMPRESSIVE
        );
        for _ in 0..20 {
            state.adjust_material(MaterialField::BondShearStrength, -1, true);
        }
        assert_eq!(
            state.config().material.bond_shear_strength,
            MIN_BONDED_SHEAR
        );
        state.config().material.validate();

        // Disabling bonds first makes zero strengths reachable again.
        state.adjust_material(MaterialField::BondTensileStrength, -1, true);
        assert!(!state.config().material.forms_bonds());
        for _ in 0..20 {
            state.adjust_material(MaterialField::BondCompressiveStrength, -1, true);
            state.adjust_material(MaterialField::BondShearStrength, -1, true);
        }
        let material = state.config().material;
        assert_eq!(material.bond_compressive_strength, 0.0);
        assert_eq!(material.bond_shear_strength, 0.0);
        material.validate();
        assert!(state.config().is_valid());
    }

    #[test]
    fn presets_stage_their_material_and_remain_editable() {
        let mut state = EditorState::default();
        for preset in SoilPreset::ALL {
            state.select_preset(preset);
            assert_eq!(state.preset(), preset);
            assert_eq!(state.config().material, preset.material());
            assert!(state.config().is_valid());
            state.config().material.validate();
        }
        // Selecting presets never touched applied configuration by itself.
        let applied_before = state.applied_config();
        assert_eq!(applied_before, SimulationConfig::DEFAULT);
        assert!(state.is_dirty());
        state.note_scene_built();
        assert!(!state.is_dirty());
        assert_eq!(
            state.applied_config().material,
            SoilPreset::Gravel.material()
        );

        // A preset seeds the values; subsequent edits are allowed and stay staged.
        state.select_preset(SoilPreset::WetSand);
        assert!(state.is_dirty());
        let wet_before = SoilPreset::WetSand.material();
        state.adjust_material(MaterialField::Cohesion, 1, false);
        assert_eq!(
            state.config().material.cohesion,
            wet_before.cohesion + 300.0
        );
        assert_eq!(state.preset(), SoilPreset::WetSand);
        assert_eq!(
            state.applied_config().material,
            SoilPreset::Gravel.material()
        );
        // Choosing the same preset again restores its starting values.
        state.select_preset(SoilPreset::WetSand);
        assert_eq!(state.config().material, wet_before);
        state.select_preset(SoilPreset::DrySoil);
        assert_eq!(state.config().material, ParticleMaterial::DRY_SOIL);
    }

    #[test]
    fn count_and_drop_height_are_stepped_clamped_and_staged() {
        let mut state = EditorState::default();
        let applied = state.applied_config();
        state.adjust_particle_count(1, false);
        assert_eq!(state.particle_count(), 2_304);
        assert!(state.is_dirty());
        assert_eq!(state.applied_config(), applied);
        state.adjust_particle_count(1, true);
        assert_eq!(state.particle_count(), 2_304 + 1_024);
        state.adjust_particle_count(0, false);
        assert_eq!(state.particle_count(), 2_304 + 1_024);
        for _ in 0..100 {
            state.adjust_particle_count(1, true);
        }
        assert_eq!(state.particle_count(), MAX_PARTICLE_COUNT);
        for _ in 0..100 {
            state.adjust_particle_count(-1, true);
        }
        assert_eq!(state.particle_count(), MIN_PARTICLE_COUNT);

        state.adjust_drop_height(1, false);
        assert!((state.drop_height() - 0.75).abs() < 1.0e-6);
        state.adjust_drop_height(1, true);
        assert!((state.drop_height() - 1.75).abs() < 1.0e-6);
        state.adjust_drop_height(0, false);
        assert!((state.drop_height() - 1.75).abs() < 1.0e-6);
        for _ in 0..100 {
            state.adjust_drop_height(1, true);
        }
        assert_eq!(state.drop_height(), MAX_DROP_HEIGHT);
        for _ in 0..100 {
            state.adjust_drop_height(-1, true);
        }
        assert_eq!(state.drop_height(), MIN_DROP_HEIGHT);
        assert!(state.config().is_valid());

        assert_eq!(state.applied_config(), applied);
        state.note_scene_built();
        assert!(!state.is_dirty());
        assert_eq!(state.applied_config(), state.config());
        assert_eq!(state.applied_config().particle_count, MIN_PARTICLE_COUNT);
        assert_eq!(state.applied_config().drop_height, MIN_DROP_HEIGHT);
    }

    #[test]
    fn display_mode_controls_switch_each_mode_live_without_dirtying_settings() {
        let mut state = EditorState::default();
        assert_eq!(state.display_mode(), ParticleDisplayMode::Soil);
        let applied = state.applied_config();
        for mode in ParticleDisplayMode::ALL {
            state.set_display_mode(mode);
            assert_eq!(state.display_mode(), mode);
            assert!(!state.is_dirty());
            assert_eq!(state.applied_config(), applied);
            assert_eq!(state.config(), applied);
        }
        state.set_display_mode(ParticleDisplayMode::Soil);
        for mode in [
            ParticleDisplayMode::Spheres,
            ParticleDisplayMode::Both,
            ParticleDisplayMode::Soil,
        ] {
            let outcome = click_control(&mut state, Control::DisplayMode(mode), false);
            assert!(outcome.changed);
            assert!(!outcome.restart_requested);
            assert_eq!(state.display_mode(), mode);
            assert!(!state.is_dirty());
            assert_eq!(state.applied_config(), applied);
        }
        // Clicking the already selected mode is a no-op.
        let outcome = click_control(
            &mut state,
            Control::DisplayMode(ParticleDisplayMode::Soil),
            false,
        );
        assert_eq!(outcome, EditorOutcome::default());
    }

    #[test]
    fn display_mode_buttons_are_numbered_in_soil_spheres_both_order() {
        let state = EditorState::default();
        let layout = state.build_layout(1_280, 720, 1.0);
        let row = layout
            .rows
            .iter()
            .find(|row| matches!(&row.kind, RowKind::Display { .. }))
            .expect("display mode row exists");
        let buttons: Vec<_> = row.buttons().iter().map(|button| &button.label).collect();
        assert_eq!(buttons, ["1 SOIL", "2 SPHERES", "3 BOTH"]);
        let controls: Vec<_> = row.buttons().iter().map(|button| button.control).collect();
        assert_eq!(
            controls,
            [
                Control::DisplayMode(ParticleDisplayMode::Soil),
                Control::DisplayMode(ParticleDisplayMode::Spheres),
                Control::DisplayMode(ParticleDisplayMode::Both),
            ]
        );
    }

    #[test]
    fn coarse_clicks_use_the_larger_step() {
        let mut state = EditorState::default();
        let before = state.config().material.density;
        let outcome = click_control(&mut state, parameter(MaterialField::Density, 1), true);
        assert!(outcome.changed);
        assert_eq!(state.config().material.density, before + 1_000.0);
        let outcome = click_control(&mut state, parameter(MaterialField::Density, -1), false);
        assert!(outcome.changed);
        assert_eq!(state.config().material.density, before + 600.0);
        state.config().material.validate();

        let drop_before = state.drop_height();
        click_control(&mut state, Control::DropHeight { direction: 1 }, true);
        assert!((state.drop_height() - (drop_before + 1.0)).abs() < 1.0e-6);
        let count_before = state.particle_count();
        click_control(&mut state, Control::ParticleCount { direction: -1 }, true);
        assert_eq!(state.particle_count(), count_before - 1_024);
    }

    #[test]
    fn clicking_preset_count_drop_mode_and_restart_buttons_dispatches_their_controls() {
        let mut state = EditorState::default();
        let outcome = click_control(&mut state, Control::Preset(SoilPreset::Gravel), false);
        assert!(outcome.changed);
        assert!(!outcome.restart_requested);
        assert_eq!(state.preset(), SoilPreset::Gravel);
        assert_eq!(state.config().material, SoilPreset::Gravel.material());
        assert!(state.is_dirty());

        let outcome = click_control(&mut state, Control::ParticleCount { direction: 1 }, false);
        assert!(outcome.changed);
        assert_eq!(state.particle_count(), 2_304);
        let outcome = click_control(&mut state, Control::DropHeight { direction: 1 }, false);
        assert!(outcome.changed);
        assert!((state.drop_height() - 0.75).abs() < 1.0e-6);
        let outcome = click_control(
            &mut state,
            Control::DisplayMode(ParticleDisplayMode::Spheres),
            false,
        );
        assert!(outcome.changed);
        assert_eq!(state.display_mode(), ParticleDisplayMode::Spheres);

        let before_restart = state.config();
        let outcome = click_control(&mut state, Control::Restart, false);
        assert!(outcome.restart_requested);
        assert!(!outcome.changed);
        // The button only requests the restart; the application applies with note_scene_built.
        assert_eq!(state.config(), before_restart);
        assert!(state.is_dirty());
        state.note_scene_built();
        assert!(!state.is_dirty());
        assert_eq!(state.applied_config(), before_restart);
        // Restarting never resets the live display mode.
        assert_eq!(state.display_mode(), ParticleDisplayMode::Spheres);
    }

    #[test]
    fn clicks_outside_buttons_do_nothing() {
        let mut state = EditorState::default();
        let before = state.config();
        for (x, y) in [(5.0_f64, 5.0), (5.0, 100.0), (900.0, 700.0), (300.0, 30.0)] {
            let outcome = state.click(x, y, 1280, 720, 1.0, false);
            assert_eq!(
                outcome,
                EditorOutcome::default(),
                "({x}, {y}) activated a control"
            );
            assert_eq!(state.config(), before);
        }
        // A click on a label/value row but outside its +/- buttons must not edit anything.
        let layout = state.build_layout(1280, 720, 1.0);
        let row = layout
            .rows
            .iter()
            .find(
                |row| matches!(&row.kind, RowKind::LabelValue { label, .. } if *label == "PARTICLE DENSITY"),
            )
            .expect("density row exists");
        let y = row.top - layout.scroll + row.height * 0.5;
        let x = VALUE_RIGHT - 10.0;
        let outcome = state.click(x as f64, y as f64, 1280, 720, 1.0, false);
        assert_eq!(outcome, EditorOutcome::default());
        assert_eq!(state.config(), before);
        assert_eq!(state.display_mode(), ParticleDisplayMode::Soil);
        // An empty click clears neither the staged settings nor the applied scene.
        assert!(!state.is_dirty());
    }

    #[test]
    fn hit_testing_follows_dpi_scaling_and_logical_layout() {
        let mut state = EditorState::default();
        // The same logical control is hit at 2x physical pixels/scale.
        let (lx, ly) = button_center_logical(&state, 1280, 720, 1.0, Control::Restart);
        let outcome = state.click(lx as f64 * 2.0, ly as f64 * 2.0, 2_560, 1_440, 2.0, false);
        assert!(outcome.restart_requested);

        // 1920x1080 at scale 1.5 has the same logical viewport as 1280x720 at scale 1.0.
        let wanted = parameter(MaterialField::Density, 1);
        let (lx, ly) = button_center_logical(&state, 1_920, 1_080, 1.5, wanted);
        let before = state.config().material.density;
        let outcome = state.click(lx as f64 * 1.5, ly as f64 * 1.5, 1_920, 1_080, 1.5, false);
        assert!(outcome.changed);
        assert_eq!(state.config().material.density, before + 400.0);

        // Pointer hover is stored in the same logical coordinates.
        state.pointer_left();
        let plain = state.vertices(1_920, 1_080, 1.5);
        state.pointer_moved(lx as f64 * 1.5, ly as f64 * 1.5, 1.5);
        let hovered = state.vertices(1_920, 1_080, 1.5);
        assert_ne!(
            plain, hovered,
            "hover must change the button's vertex colors"
        );
        state.pointer_left();
        assert_eq!(state.vertices(1_920, 1_080, 1.5), plain);
    }

    #[test]
    fn panel_layout_fits_the_default_window_without_overlapping_buttons() {
        let state = EditorState::default();
        assert_eq!(CONTENT_LEFT + CONTENT_WIDTH, CONTENT_RIGHT);

        for (width, height, scale) in [
            (1_280_u32, 720_u32, 1.0_f64),
            (1_600, 900, 1.25),
            (1_920, 1_080, 1.5),
            (2_560, 1_440, 2.0),
        ] {
            let layout = state.build_layout(width, height, scale);
            assert_eq!(layout.logical_scale, scale as f32);
            assert!((layout.viewport_width - width as f32 / scale as f32).abs() < 1.0e-3);
            assert!((layout.viewport_height - height as f32 / scale as f32).abs() < 1.0e-3);
            // Each case has a 1280x720 logical viewport, so the whole panel must fit.
            assert_eq!(layout.max_scroll(), 0.0);
            assert!(
                PANEL_TOP + layout.content_height <= height as f32 / scale as f32,
                "panel would not fit at {width}x{height} @ {scale}"
            );

            let mut previous_bottom = PANEL_TOP;
            let mut total_buttons = 0_usize;
            for row in &layout.rows {
                assert!(row.top >= previous_bottom - 0.01, "rows overlap vertically");
                assert!(row.height >= GLYPH_HEIGHT);
                assert!(row.top + row.height <= PANEL_TOP + layout.content_height + 0.01);
                previous_bottom = row.top + row.height;
                let mut buttons = row.buttons().to_vec();
                total_buttons += buttons.len();
                buttons.sort_by(|a, b| a.rect.x0.total_cmp(&b.rect.x0));
                let mut previous_right = PANEL_X;
                for button in &buttons {
                    assert!(button.rect.x0 >= CONTENT_LEFT - 0.01);
                    assert!(button.rect.x1 <= CONTENT_RIGHT + 0.01);
                    assert!(
                        button.rect.x0 >= previous_right - 0.01,
                        "buttons overlap: {button:?}"
                    );
                    assert!(button.rect.y0 >= row.top - 0.01);
                    assert!(button.rect.y1 <= row.top + row.height + 0.01);
                    let label_width = text_width(&button.label, GLYPH_PIXEL);
                    assert!(
                        label_width <= button.rect.x1 - button.rect.x0 + 0.01,
                        "label {:?} does not fit its {}px button",
                        button.label,
                        button.rect.x1 - button.rect.x0
                    );
                    previous_right = button.rect.x1;
                }
            }
            assert_eq!(total_buttons, 3 + 2 + 2 + 1 + 4 + 14 * 2);
            assert_eq!(total_buttons, 40);
        }
        assert!(state.build_layout(960, 480, 1.0).max_scroll() > 0.0);
        // The CPU warning is an extra row and is only present on the CPU backend.
        let mut cpu_state = EditorState::default();
        let without = cpu_state.build_layout(1_280, 720, 1.0).content_height;
        cpu_state.set_cpu_active(true);
        assert!(cpu_state.cpu_active());
        let with = cpu_state.build_layout(1_280, 720, 1.0).content_height;
        assert_eq!(with - without, 16.0);
        cpu_state.set_cpu_active(false);
        assert_eq!(
            cpu_state.build_layout(1_280, 720, 1.0).content_height,
            without
        );
    }

    #[test]
    fn panel_scrolls_when_it_does_not_fit_and_clicks_follow_the_scroll_offset() {
        let (width, height) = (960_u32, 480_u32);
        let mut state = EditorState::default();
        let layout = state.build_layout(width, height, 1.0);
        assert!(layout.max_scroll() > 0.0);
        assert!(
            !layout.row_visible(layout.rows.last().expect("hint rows exist")),
            "the last hint row should be below the fold before scrolling"
        );

        // Wheel down inside the panel scrolls toward the bottom.
        assert!(state.scroll_panel(60.0, 100.0, -10.0, width, height, 1.0));
        assert!(state.scroll > 0.0);
        // Wheel events outside the panel are ignored.
        let scroll_before = state.scroll;
        assert!(!state.scroll_panel(930.0, 100.0, -10.0, width, height, 1.0));
        assert!(!state.scroll_panel(60.0, 20.0, -10.0, width, height, 1.0));
        assert_eq!(state.scroll, scroll_before);
        // Positive lines scroll back up, clamped at zero.
        for _ in 0..20 {
            state.scroll_panel(60.0, 100.0, 10.0, width, height, 1.0);
        }
        assert_eq!(state.scroll, 0.0);

        // Scroll fully down: the last parameter row must now be visible, and its + button
        // must resolve through the same scroll offset.
        for _ in 0..20 {
            state.scroll_panel(60.0, 100.0, -10.0, width, height, 1.0);
        }
        let layout = state.build_layout(width, height, 1.0);
        assert!((layout.scroll - layout.max_scroll()).abs() < 1.0e-3);
        let row = layout
            .rows
            .iter()
            .rev()
            .find(|row| {
                matches!(&row.kind, RowKind::LabelValue { label, .. } if *label == "BOND DAMPING")
            })
            .expect("bond damping row exists");
        assert!(layout.row_visible(row));
        let plus = row
            .buttons()
            .iter()
            .find(|button| {
                button.control
                    == Control::Parameter {
                        field: MaterialField::BondDamping,
                        direction: 1,
                    }
            })
            .expect("bond damping + button exists");
        let rect = plus.rect.shifted(-layout.scroll);
        let (x, y) = ((rect.x0 + rect.x1) * 0.5, (rect.y0 + rect.y1) * 0.5);
        let before = state.config().material.bond_damping;
        let outcome = state.click(x as f64, y as f64, width, height, 1.0, false);
        assert!(outcome.changed);
        assert!((state.config().material.bond_damping - (before + 0.1)).abs() < 1.0e-4);

        // Scroll just far enough to clip the count row at the top. Its + button still overlaps
        // the visible panel area, but a clipped row must be neither drawn nor interactive.
        let count_plus = layout
            .rows
            .iter()
            .find_map(|row| {
                row.buttons()
                    .iter()
                    .find(|button| button.control == Control::ParticleCount { direction: 1 })
                    .map(|button| button.rect)
            })
            .expect("particle count + button exists");
        let clipped_scroll = count_plus.y0 - PANEL_TOP + 1.0;
        assert!(clipped_scroll > 0.0 && clipped_scroll <= layout.max_scroll());
        state.scroll = clipped_scroll;
        let layout = state.build_layout(width, height, 1.0);
        let clipped = count_plus.shifted(-layout.scroll);
        assert!(clipped.y0 < PANEL_TOP && clipped.y1 > PANEL_TOP);
        let (x, y) = (
            (clipped.x0 + clipped.x1) * 0.5,
            (clipped.y0 + clipped.y1) * 0.5,
        );
        let count_before = state.particle_count();
        let outcome = state.click(x as f64, y as f64, width, height, 1.0, false);
        assert_eq!(outcome, EditorOutcome::default());
        assert_eq!(state.particle_count(), count_before);
    }

    #[test]
    fn vertices_are_finite_triangles_in_ndc_and_use_linear_opaque_colors() {
        let state = EditorState::default();
        let vertices = state.vertices(1_280, 720, 1.0);
        assert!(!vertices.is_empty());
        assert_eq!(vertices.len() % 6, 0);
        for vertex in &vertices {
            assert!(vertex.position[0].is_finite() && vertex.position[1].is_finite());
            assert!(vertex.position[0].abs() <= 1.0 + 1.0e-4);
            assert!(vertex.position[1].abs() <= 1.0 + 1.0e-4);
            assert!(vertex.color.iter().all(|channel| channel.is_finite()));
            assert_eq!(vertex.color[3], 1.0, "the HUD pipeline has no blending");
        }
        assert!(state.vertices(0, 720, 1.0).is_empty());
        assert!(state.vertices(1_280, 0, 1.0).is_empty());

        // The panel's background pixel color is authored in sRGB and stored linearly.
        let background_vertex = vertices
            .iter()
            .find(|vertex| {
                vertex.color[0] == srgb_channel_to_linear(0x15)
                    && vertex.color[1] == srgb_channel_to_linear(0x1B)
                    && vertex.color[2] == srgb_channel_to_linear(0x22)
            })
            .expect("panel background quad exists");
        assert!(background_vertex.color[0] < 0.02);
        assert!((background_vertex.position[0] + 1.0 - 2.0 * PANEL_X / 1_280.0).abs() < 1.0e-4);

        let scaled = state.vertices(2_560, 1_440, 2.0);
        assert!(!scaled.is_empty());
        assert_eq!(scaled.len() % 6, 0);
        assert!(scaled.iter().all(|vertex| vertex
            .position
            .iter()
            .all(|value| value.is_finite() && value.abs() <= 1.0 + 1.0e-4)));
    }
}
