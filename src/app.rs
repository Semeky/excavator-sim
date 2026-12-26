//! Window lifecycle, input handling, fixed physics stepping and FPS measurement.

use crate::hud::FpsCounter;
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
use winit::dpi::LogicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{Key, NamedKey};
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
                let particles = ParticleDemo::gpu(renderer.device(), renderer.queue());
                let particle_count = particles.particle_count();
                renderer.reset_particle_effects();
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
                let demo = self
                    .particles
                    .as_ref()
                    .expect("particle demo exists while a particle mode is active");
                renderer.render_particles(
                    demo.render_source(),
                    demo.render_boxes(),
                    fps,
                    scale_factor,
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
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        match mode {
            DemoMode::Rigid => {
                eprintln!("SIMP Engine | mode: rigid bodies (CPU) | 3 cubes");
            }
            DemoMode::ParticlesCpu => {
                let particles = ParticleDemo::cpu();
                self.particle_clock = Self::new_particle_clock();
                eprintln!(
                    "SIMP Engine | mode: particles (CPU) | {} particles",
                    particles.particle_count()
                );
                self.particles = Some(particles);
                renderer.reset_particle_effects();
            }
            DemoMode::ParticlesGpu => {
                let particles = ParticleDemo::gpu(renderer.device(), renderer.queue());
                self.particle_clock = Self::new_particle_clock();
                eprintln!(
                    "SIMP Engine | mode: particles (GPU) | {} particles",
                    particles.particle_count()
                );
                self.particles = Some(particles);
                renderer.reset_particle_effects();
            }
        }
        self.mode = mode;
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
                }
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
