//! Window lifecycle, input handling, fixed physics stepping and FPS measurement.

use crate::editor::EditorState;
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
enum DemoMode {
    Rigid,
    ParticlesCpu,
    #[default]
    ParticlesGpu,
}

#[derive(Default)]
pub struct SimpApp {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    scene: Scene,
    particles: Option<ParticleDemo>,
    mode: DemoMode,
    last_frame: Option<Instant>,
    physics_clock: FixedTimestep,
    particle_clock: FixedTimestep,
    fps_counter: FpsCounter,
    editor: EditorState,
    cursor: Option<PhysicalPosition<f64>>,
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
                self.mode = DemoMode::ParticlesGpu;
                eprintln!(
                    "SIMP Engine | mode: particles (GPU) | {} particles",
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
            DemoMode::ParticlesCpu | DemoMode::ParticlesGpu => {
                let demo = self
                    .particles
                    .as_mut()
                    .expect("particle demo exists while a particle mode is active");
                self.particle_clock
                    .advance(delta_seconds, || demo.step(PARTICLE_STEP_SECONDS));
            }
        }
        let fps = self.fps_counter.record_frame(now);
        let scale_factor = window.scale_factor();

        let render_result = match self.mode {
            DemoMode::Rigid => renderer.render(&self.scene, fps, scale_factor),
            DemoMode::ParticlesCpu | DemoMode::ParticlesGpu => {
                let display_mode = self.editor.display_mode();
                let overlay = self.editor.vertices(size.width, size.height, scale_factor);
                let demo = self
                    .particles
                    .as_ref()
                    .expect("particle demo exists while a particle mode is active");
                renderer.render_particles(
                    demo.render_source(),
                    demo.render_boxes(),
                    fps,
                    scale_factor,
                    &overlay,
                    display_mode,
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
        match mode {
            DemoMode::Rigid => {
                eprintln!("SIMP Engine | mode: rigid bodies (CPU) | 3 cubes");
                self.editor.set_cpu_active(false);
                self.mode = mode;
            }
            DemoMode::ParticlesCpu | DemoMode::ParticlesGpu => {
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
            DemoMode::ParticlesGpu => {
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
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.reset_particle_effects();
        }
        self.editor.note_scene_built();
        self.editor.set_cpu_active(mode == DemoMode::ParticlesCpu);
        debug_assert_eq!(self.editor.cpu_active(), mode == DemoMode::ParticlesCpu);
        self.mode = mode;
        let backend = if mode == DemoMode::ParticlesCpu {
            "CPU"
        } else {
            "GPU"
        };
        eprintln!(
            "SIMP Engine | mode: particles ({backend}) | {particle_count} particles | preset {} | drop {:.2} m | density {:.0} kg/m3",
            self.editor.preset().name(),
            self.editor.drop_height(),
            config.material.density
        );
        true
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
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && !event.repeat =>
            {
                if event.logical_key == Key::Named(NamedKey::Escape) {
                    event_loop.exit();
                    return;
                }
                let selected_mode = match &event.logical_key {
                    Key::Character(character) if character.as_str() == "1" => Some(DemoMode::Rigid),
                    Key::Character(character) if character.as_str() == "2" => {
                        Some(DemoMode::ParticlesCpu)
                    }
                    Key::Character(character) if character.as_str() == "3" => {
                        Some(DemoMode::ParticlesGpu)
                    }
                    _ => None,
                };
                if let Some(mode) = selected_mode {
                    self.switch_mode(mode);
                } else if matches!(event.physical_key, PhysicalKey::Code(KeyCode::KeyR))
                    && matches!(self.mode, DemoMode::ParticlesCpu | DemoMode::ParticlesGpu)
                {
                    // R restarts the active particle backend with the staged settings.
                    // The display mode stays live and is never reset by a restart.
                    self.rebuild_particle_scene(self.mode);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor = Some(position);
                if matches!(self.mode, DemoMode::ParticlesCpu | DemoMode::ParticlesGpu) {
                    if let Some(window) = &self.window {
                        self.editor
                            .pointer_moved(position.x, position.y, window.scale_factor());
                    }
                }
            }
            WindowEvent::CursorLeft { .. } => {
                self.cursor = None;
                self.editor.pointer_left();
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if matches!(self.mode, DemoMode::ParticlesCpu | DemoMode::ParticlesGpu) {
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
                if matches!(self.mode, DemoMode::ParticlesCpu | DemoMode::ParticlesGpu) {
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
