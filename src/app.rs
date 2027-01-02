//! Window lifecycle, input handling, fixed physics stepping and FPS measurement.

use crate::editor::EditorState;
use crate::excavator::Excavator;
use crate::hud::FpsCounter;
use crate::particle_view::ParticleDisplayMode;
use crate::particles::ParticleDemo;
use crate::physics::{FixedTimestep, DEFAULT_FIXED_DT, DEFAULT_MAX_FRAME_DELTA_SECONDS};
use crate::renderer::Renderer;
use crate::scene::Scene;
use simp_particles::{
    DEFAULT_MAX_FRAME_DELTA_SECONDS as PARTICLE_MAX_FRAME_DELTA_SECONDS,
    DEFAULT_MAX_STEPS_PER_FRAME as PARTICLE_MAX_STEPS_PER_FRAME,
    DEFAULT_STEP_SECONDS as PARTICLE_STEP_SECONDS,
};
use std::error::Error;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition};
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{Key, KeyCode, ModifiersState, NamedKey, PhysicalKey};
use winit::window::{Window, WindowId};

pub type AppError = Box<dyn Error + Send + Sync + 'static>;

const WINDOW_TITLE: &str = concat!("SIMP Engine v", env!("CARGO_PKG_VERSION"));
const INITIAL_WIDTH: u32 = 1280;
const INITIAL_HEIGHT: u32 = 720;
const MIN_WIDTH: f64 = 320.0;
const MIN_HEIGHT: f64 = 180.0;
/// Avoids a large physics catch-up burst after the window was occluded or the process stalled.
const MAX_FRAME_DELTA_SECONDS: f32 = DEFAULT_MAX_FRAME_DELTA_SECONDS;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
// Legacy demo paths remain available internally for renderer and physics maintenance.
// The only interactive scene is Excavator.
enum DemoMode {
    #[allow(dead_code)]
    Rigid,
    #[allow(dead_code)]
    ParticlesCpu,
    #[allow(dead_code)]
    ParticlesGpu,
    #[default]
    Excavator,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shortcut {
    DisplayMode(ParticleDisplayMode),
    DemoMode(DemoMode),
    Restart,
}

/// Maps a keyboard event to its action.
///
/// Number keys `1`/`2`/`3` select the three soil display modes:
/// `1` soil only, `2` spheres only, `3` soil and spheres.
/// Legacy scene shortcuts F1/F2/F3 are intentionally unassigned.
fn shortcut_for_key(logical_key: &Key, physical_key: PhysicalKey) -> Option<Shortcut> {
    if let Key::Character(character) = logical_key {
        let display_mode = match character.as_str() {
            "1" => Some(ParticleDisplayMode::Soil),
            "2" => Some(ParticleDisplayMode::Spheres),
            "3" => Some(ParticleDisplayMode::Both),
            _ => None,
        };
        if let Some(display_mode) = display_mode {
            return Some(Shortcut::DisplayMode(display_mode));
        }
    }
    match physical_key {
        PhysicalKey::Code(KeyCode::F4) => Some(Shortcut::DemoMode(DemoMode::Excavator)),
        PhysicalKey::Code(KeyCode::KeyR) => Some(Shortcut::Restart),
        _ => None,
    }
}

#[derive(Default)]
pub struct SimpApp {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    scene: Scene,
    particles: Option<ParticleDemo>,
    excavator: Excavator,
    mode: DemoMode,
    last_particle_mode: DemoMode,
    last_frame: Option<Instant>,
    physics_clock: FixedTimestep,
    particle_clock: FixedTimestep,
    fps_counter: FpsCounter,
    editor: EditorState,
    cursor: Option<PhysicalPosition<f64>>,
    camera_dragging: bool,
    modifiers: ModifiersState,
    occluded: bool,
    fatal_error: Option<AppError>,
}

impl SimpApp {
    pub fn new() -> Self {
        Self {
            particle_clock: Self::new_particle_clock(),
            ..Self::default()
        }
    }

    fn new_particle_clock() -> FixedTimestep {
        FixedTimestep::new(
            PARTICLE_STEP_SECONDS,
            PARTICLE_MAX_STEPS_PER_FRAME,
            PARTICLE_MAX_FRAME_DELTA_SECONDS,
        )
    }

    /// Returns the error that stopped the event loop, if any.
    pub fn take_fatal_error(&mut self) -> Option<AppError> {
        self.fatal_error.take()
    }

    fn initialize(&mut self, event_loop: &ActiveEventLoop) {
        let attributes = Window::default_attributes()
            .with_title(WINDOW_TITLE)
            .with_inner_size(LogicalSize::new(
                f64::from(INITIAL_WIDTH),
                f64::from(INITIAL_HEIGHT),
            ))
            .with_min_inner_size(LogicalSize::new(MIN_WIDTH, MIN_HEIGHT));

        let window = match event_loop.create_window(attributes) {
            Ok(window) => Arc::new(window),
            Err(error) => {
                self.fail(
                    event_loop,
                    format!("failed to create the application window: {error}").into(),
                );
                return;
            }
        };

        let size = window.inner_size();
        match Renderer::new(window.clone(), size.width, size.height) {
            Ok(mut renderer) => {
                let config = self.editor.config();
                debug_assert!(config.is_valid());
                let particles = ParticleDemo::gpu(renderer.device(), renderer.queue(), config);
                let particle_count = particles.particle_count();
                renderer.reset_particle_effects();
                self.editor.note_scene_built();
                self.editor.set_cpu_active(false);
                // Every launch starts in the shared contract's default hybrid display mode.
                self.editor.set_display_mode(ParticleDisplayMode::default());
                self.window = Some(window.clone());
                self.renderer = Some(renderer);
                self.particles = Some(particles);
                self.mode = DemoMode::Excavator;
                self.last_particle_mode = self.mode;
                eprintln!(
                    "SIMP Engine | mode: excavator (GPU) | {} particles",
                    particle_count
                );
                window.request_redraw();
            }
            Err(error) => self.fail(event_loop, error),
        }
    }

    fn draw(&mut self, event_loop: &ActiveEventLoop, window_id: WindowId) {
        let Some(window) = self
            .window
            .as_ref()
            .filter(|window| window.id() == window_id)
            .cloned()
        else {
            return;
        };
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };

        // A minimized window has no drawable area. The swap chain keeps its last valid size
        // until the platform reports a new non-zero Resized event.
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }

        let now = Instant::now();
        let delta_seconds = self
            .last_frame
            .map(|last_frame| now.duration_since(last_frame).as_secs_f32())
            .unwrap_or(0.0)
            .min(MAX_FRAME_DELTA_SECONDS);
        self.last_frame = Some(now);
        match self.mode {
            DemoMode::Rigid => {
                let world = &mut self.scene.world;
                self.physics_clock
                    .advance(delta_seconds, || world.step(DEFAULT_FIXED_DT));
            }
            DemoMode::Excavator => {
                let machine = &mut self.excavator;
                let demo = self.particles.as_mut().expect("excavator soil exists");
                self.physics_clock.advance(delta_seconds, || {
                    let previous = machine.clone();
                    machine.step(DEFAULT_FIXED_DT);
                    let bodies = machine.contact_bodies(&previous, DEFAULT_FIXED_DT);
                    demo.step_with_bodies(&bodies, PARTICLE_STEP_SECONDS, 4);
                });
            }
            DemoMode::ParticlesCpu | DemoMode::ParticlesGpu => {
                let demo = self
                    .particles
                    .as_mut()
                    .expect("particle demo exists while a particle mode is active");
                let mut steps = 0;
                self.particle_clock.advance(delta_seconds, || steps += 1);
                demo.step_many(PARTICLE_STEP_SECONDS, steps);
            }
        }
        let fps = self.fps_counter.record_frame(now);
        let scale_factor = window.scale_factor();

        let render_result = match self.mode {
            DemoMode::Rigid => renderer.render(&self.scene, fps, scale_factor),
            DemoMode::ParticlesCpu | DemoMode::ParticlesGpu | DemoMode::Excavator => {
                let display_mode = self.editor.display_mode();
                self.editor.set_emission_progress(
                    self.particles
                        .as_ref()
                        .and_then(ParticleDemo::emission_progress),
                );
                let mut overlay = self.editor.vertices(size.width, size.height, scale_factor);
                overlay.extend(
                    self.excavator
                        .overlay(size.width, size.height, scale_factor),
                );
                let demo = self
                    .particles
                    .as_ref()
                    .expect("particle demo exists while a particle mode is active");
                renderer.set_particle_visual_preset(match self.editor.preset() {
                    simp_particles::SoilPreset::DrySoil => {
                        crate::particle_visuals::ParticleVisualPreset::Soil
                    }
                    simp_particles::SoilPreset::DrySand => {
                        crate::particle_visuals::ParticleVisualPreset::Sand
                    }
                    simp_particles::SoilPreset::WetSand => {
                        crate::particle_visuals::ParticleVisualPreset::WetSand
                    }
                    simp_particles::SoilPreset::Gravel => {
                        crate::particle_visuals::ParticleVisualPreset::Gravel
                    }
                });
                renderer.render_particles(
                    demo.render_source(),
                    demo.render_boxes(),
                    fps,
                    scale_factor,
                    &overlay,
                    display_mode,
                    (self.mode == DemoMode::Excavator).then_some(&self.excavator),
                )
            }
        };
        if let Err(error) = render_result {
            match error {
                wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated => {
                    // Rebuild the swap chain (and depth target if the size also changed).
                    renderer.resize(size.width, size.height);
                    window.request_redraw();
                }
                wgpu::SurfaceError::Timeout | wgpu::SurfaceError::Other => {
                    // Transient acquisition failure: try again on the next redraw.
                    window.request_redraw();
                }
                wgpu::SurfaceError::OutOfMemory => {
                    self.fail(event_loop, "the graphics device ran out of memory".into());
                }
            }
        }
    }

    fn fail(&mut self, event_loop: &ActiveEventLoop, error: AppError) {
        eprintln!("SIMP Engine: fatal error: {error}");
        self.renderer = None;
        self.fatal_error = Some(error);
        event_loop.exit();
    }

    fn switch_mode(&mut self, mode: DemoMode) {
        if self.renderer.is_none() {
            return;
        }
        self.excavator.keys.clear();
        match mode {
            DemoMode::Rigid => {
                eprintln!("SIMP Engine | mode: rigid bodies (CPU) | 3 cubes");
                self.editor.set_cpu_active(false);
                self.mode = mode;
            }
            DemoMode::ParticlesCpu | DemoMode::ParticlesGpu | DemoMode::Excavator => {
                self.rebuild_particle_scene(mode);
            }
        }
    }

    /// Builds a fresh particle scene from the editor's staged configuration.
    ///
    /// The particle fixed-timestep clock and the renderer-owned dust/surface history are
    /// reset together with the world, so the clod falls again from its configured height.
    /// The live display mode is kept because the editor stores it separately.
    fn rebuild_particle_scene(&mut self, mode: DemoMode) -> bool {
        let config = self.editor.config();
        debug_assert!(config.is_valid());
        let particles = match mode {
            DemoMode::ParticlesCpu => ParticleDemo::cpu(config),
            DemoMode::ParticlesGpu | DemoMode::Excavator => {
                let Some(renderer) = self.renderer.as_mut() else {
                    return false;
                };
                ParticleDemo::gpu(renderer.device(), renderer.queue(), config)
            }
            DemoMode::Rigid => return false,
        };
        let particle_count = particles.particle_count();
        debug_assert_eq!(particle_count, self.editor.particle_count());
        self.particles = Some(particles);
        self.particle_clock = Self::new_particle_clock();
        self.physics_clock = FixedTimestep::default();
        if mode == DemoMode::Excavator {
            self.excavator = Excavator::default();
        }
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.reset_particle_effects();
        }
        self.editor.note_scene_built();
        self.editor.set_cpu_active(mode == DemoMode::ParticlesCpu);
        debug_assert_eq!(self.editor.cpu_active(), mode == DemoMode::ParticlesCpu);
        self.mode = mode;
        if mode != DemoMode::Excavator {
            self.last_particle_mode = mode;
        }
        let backend = if mode == DemoMode::ParticlesCpu {
            "CPU"
        } else {
            "GPU"
        };
        eprintln!(
            "SIMP Engine | mode: {} ({backend}) | {particle_count} particles | preset {} | drop {:.2} m | density {:.0} kg/m3",
            if mode == DemoMode::Excavator { "excavator" } else { "particles" },
            self.editor.preset().name(),
            if mode == DemoMode::Excavator { config.drop_height } else { self.editor.drop_height() },
            config.material.density
        );
        true
    }

    /// Switches the live soil display mode. When the rigid demo is active, also opens the
    /// most recently used particle backend so the newly selected mode is immediately visible.
    fn select_display_mode(&mut self, display_mode: ParticleDisplayMode) {
        self.editor.set_display_mode(display_mode);
        if self.renderer.is_some()
            && !matches!(
                self.mode,
                DemoMode::ParticlesCpu | DemoMode::ParticlesGpu | DemoMode::Excavator
            )
        {
            let backend = self.last_particle_mode;
            self.rebuild_particle_scene(backend);
        }
    }
}

impl ApplicationHandler for SimpApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            self.initialize(event_loop);
        } else if let Some(window) = &self.window {
            self.last_frame = None;
            window.request_redraw();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        if self
            .window
            .as_ref()
            .is_none_or(|window| window.id() != window_id)
        {
            return;
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Focused(false) => {
                self.camera_dragging = false;
                self.cursor = None;
                self.excavator.keys.clear();
                self.excavator.speed = 0.0;
                self.last_frame = None;
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if self.mode == DemoMode::Excavator {
                        if event.state == ElementState::Pressed {
                            self.excavator.keys.insert(code);
                        } else {
                            self.excavator.keys.remove(&code);
                        }
                        if code == KeyCode::KeyC
                            && event.state == ElementState::Pressed
                            && !event.repeat
                        {
                            self.excavator.cab_camera = !self.excavator.cab_camera;
                        }
                    }
                }
                if event.state != ElementState::Pressed || event.repeat {
                    return;
                }
                if event.logical_key == Key::Named(NamedKey::Escape) {
                    event_loop.exit();
                    return;
                }
                match shortcut_for_key(&event.logical_key, event.physical_key) {
                    Some(Shortcut::DisplayMode(display_mode)) => {
                        self.select_display_mode(display_mode);
                    }
                    Some(Shortcut::DemoMode(mode)) => self.switch_mode(mode),
                    Some(Shortcut::Restart)
                        if matches!(
                            self.mode,
                            DemoMode::ParticlesCpu | DemoMode::ParticlesGpu | DemoMode::Excavator
                        ) =>
                    {
                        // R restarts the active particle backend with the staged settings.
                        // The display mode stays live and is never reset by a restart.
                        self.rebuild_particle_scene(self.mode);
                    }
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.mode == DemoMode::Excavator && self.camera_dragging {
                    if let (Some(previous), Some(window)) = (self.cursor, &self.window) {
                        let scale = window.scale_factor();
                        self.excavator.rotate_camera(
                            ((position.x - previous.x) / scale) as f32,
                            ((position.y - previous.y) / scale) as f32,
                        );
                    }
                }
                self.cursor = Some(position);
                if matches!(
                    self.mode,
                    DemoMode::ParticlesCpu | DemoMode::ParticlesGpu | DemoMode::Excavator
                ) {
                    if let Some(window) = &self.window {
                        self.editor
                            .pointer_moved(position.x, position.y, window.scale_factor());
                    }
                }
            }
            WindowEvent::CursorLeft { .. } => {
                self.camera_dragging = false;
                self.cursor = None;
                self.editor.pointer_left();
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Right,
                ..
            } => {
                self.camera_dragging =
                    self.mode == DemoMode::Excavator && state == ElementState::Pressed;
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if matches!(
                    self.mode,
                    DemoMode::ParticlesCpu | DemoMode::ParticlesGpu | DemoMode::Excavator
                ) {
                    if let (Some(position), Some(window)) = (self.cursor, &self.window) {
                        let size = window.inner_size();
                        let outcome = self.editor.click(
                            position.x,
                            position.y,
                            size.width,
                            size.height,
                            window.scale_factor(),
                            self.modifiers.shift_key(),
                        );
                        if outcome.restart_requested {
                            self.rebuild_particle_scene(self.mode);
                        }
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if matches!(
                    self.mode,
                    DemoMode::ParticlesCpu | DemoMode::ParticlesGpu | DemoMode::Excavator
                ) {
                    if let (Some(position), Some(window)) = (self.cursor, &self.window) {
                        let lines = match delta {
                            MouseScrollDelta::LineDelta(_, lines) => lines,
                            MouseScrollDelta::PixelDelta(delta) => delta.y as f32 / 24.0,
                        };
                        let size = window.inner_size();
                        self.editor.scroll_panel(
                            position.x,
                            position.y,
                            lines,
                            size.width,
                            size.height,
                            window.scale_factor(),
                        );
                    }
                }
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                self.modifiers = modifiers.state();
            }
            WindowEvent::Resized(size) => {
                if let (Some(renderer), Some(window)) = (&mut self.renderer, &self.window) {
                    renderer.resize(size.width, size.height);
                    if size.width > 0 && size.height > 0 {
                        window.request_redraw();
                    }
                }
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                if let (Some(renderer), Some(window)) = (&mut self.renderer, &self.window) {
                    let size = window.inner_size();
                    renderer.resize(size.width, size.height);
                    window.request_redraw();
                }
            }
            WindowEvent::Occluded(occluded) => {
                self.occluded = occluded;
                if occluded {
                    // Rendering and physics pause while hidden; do not catch up on resume.
                    self.last_frame = None;
                } else {
                    if let Some(window) = &self.window {
                        window.request_redraw();
                    }
                }
            }
            WindowEvent::RedrawRequested => self.draw(event_loop, window_id),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if self.occluded || self.renderer.is_none() {
            return;
        }
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key_shortcut(logical_key: Key, physical_key: KeyCode) -> Option<Shortcut> {
        shortcut_for_key(&logical_key, PhysicalKey::Code(physical_key))
    }

    #[test]
    fn number_keys_select_the_three_display_modes() {
        let cases = [
            (
                "1",
                KeyCode::Digit1,
                ParticleDisplayMode::Soil,
                (true, false),
            ),
            (
                "2",
                KeyCode::Digit2,
                ParticleDisplayMode::Spheres,
                (false, true),
            ),
            (
                "3",
                KeyCode::Digit3,
                ParticleDisplayMode::Both,
                (true, true),
            ),
        ];
        for (character, code, mode, (soil, spheres)) in cases {
            assert_eq!(
                key_shortcut(Key::Character(character.into()), code),
                Some(Shortcut::DisplayMode(mode))
            );
            assert_eq!(mode.shows_soil(), soil, "soil visibility for {character}");
            assert_eq!(
                mode.shows_spheres(),
                spheres,
                "sphere visibility for {character}"
            );
        }
    }

    #[test]
    fn legacy_scene_shortcuts_are_disabled_and_r_restarts() {
        assert_eq!(DemoMode::default(), DemoMode::Excavator);
        for (named, code) in [
            (NamedKey::F1, KeyCode::F1),
            (NamedKey::F2, KeyCode::F2),
            (NamedKey::F3, KeyCode::F3),
        ] {
            assert_eq!(key_shortcut(Key::Named(named), code), None);
        }
        assert_eq!(
            key_shortcut(Key::Named(NamedKey::F4), KeyCode::F4),
            Some(Shortcut::DemoMode(DemoMode::Excavator))
        );
        for logical_key in [Key::Character("r".into()), Key::Character("R".into())] {
            assert_eq!(
                key_shortcut(logical_key, KeyCode::KeyR),
                Some(Shortcut::Restart)
            );
        }
        assert_eq!(
            key_shortcut(Key::Character("4".into()), KeyCode::Digit4),
            None
        );
    }
}
