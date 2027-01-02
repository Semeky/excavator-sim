mod app;
#[allow(dead_code)]
mod coupling;
mod cube;
mod editor;
mod excavator;
mod excavator_renderer;
mod hud;
mod math;
mod particle_renderer;
mod particle_view;
mod particle_visuals;
mod particles;
mod physics;
mod renderer;
mod scene;
mod sphere;

use app::{AppError, SimpApp};
use winit::event_loop::{ControlFlow, EventLoop};

fn main() -> Result<(), AppError> {
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = SimpApp::new();
    event_loop.run_app(&mut app)?;

    if let Some(error) = app.take_fatal_error() {
        return Err(error);
    }

    Ok(())
}
