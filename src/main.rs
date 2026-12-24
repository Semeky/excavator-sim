mod app;
mod cube;
mod math;
mod renderer;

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
