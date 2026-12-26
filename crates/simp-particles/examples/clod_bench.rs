//! Headless CPU benchmark for the bonded soil clod:
//! `cargo run --release -p simp-particles --example clod_bench -- [count] [seconds] [preset]`
//!
//! `preset` is one of `dry_soil` (default), `wet_sand`, `dry_sand`, `gravel`.

use simp_particles::{cohesive_clod, ground, ParticleWorld, SoilPreset, DEFAULT_STEP_SECONDS};
use std::time::Instant;

fn main() {
    let mut arguments = std::env::args().skip(1);
    let count: usize = arguments
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(1_024);
    let seconds: f32 = arguments
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(6.0);
    let preset_name = arguments.next().unwrap_or_else(|| "dry_soil".to_owned());
    let material = match preset_name.as_str() {
        "dry_soil" => SoilPreset::DrySoil.material(),
        "wet_sand" => SoilPreset::WetSand.material(),
        "dry_sand" => SoilPreset::DrySand.material(),
        "gravel" => SoilPreset::Gravel.material(),
        other => panic!("unknown soil preset {other:?}"),
    };
    let radius = 0.065;
    let clod = cohesive_clod(count, radius, &material, 0.0);
    let total_bonds = clod.bonds.len();
    let mut world =
        ParticleWorld::new_with_bonds(clod.particles, clod.bonds, material, vec![ground(0.0)]);
    let steps = (seconds / DEFAULT_STEP_SECONDS).round() as u32;
    let report_every = (0.5 / DEFAULT_STEP_SECONDS).round() as u32;

    println!(
        "CPU bonded clod: {count} grains, {} bonds, {preset_name}, radius {radius} m, {steps} steps at {} Hz",
        total_bonds,
        (1.0 / DEFAULT_STEP_SECONDS).round()
    );
    let started = Instant::now();
    for step in 1..=steps {
        world.step(DEFAULT_STEP_SECONDS);
        if step % report_every == 0 || step == steps {
            let diagnostics = world.diagnostics();
            println!(
                "t={:5.2}s  ke={:9.3} J  vmax={:7.3}  vmean={:7.4}  y=[{:6.2}, {:6.2}]  contacts={}  bonds={}/{}  asleep={}",
                step as f32 * DEFAULT_STEP_SECONDS,
                diagnostics.kinetic_energy,
                diagnostics.max_speed,
                diagnostics.mean_speed,
                diagnostics.min_position[1],
                diagnostics.max_position[1],
                world.solver().last_contact_count(),
                world.active_bond_count(),
                total_bonds,
                world.solver().sleeping_count(),
            );
        }
    }
    let wall_time = started.elapsed();
    println!(
        "wall={:.3}s  realtime_factor={:.2}x  active_bonds={}  broken_bonds={}  asleep={}",
        wall_time.as_secs_f32(),
        seconds / wall_time.as_secs_f32(),
        world.active_bond_count(),
        world.broken_bond_count(),
        world.solver().sleeping_count(),
    );
    let components = bond_components(&world);
    let diagnostics = world.diagnostics();
    println!(
        "bounds: x=[{:.2}, {:.2}] y=[{:.2}, {:.2}] z=[{:.2}, {:.2}]",
        diagnostics.min_position[0],
        diagnostics.max_position[0],
        diagnostics.min_position[1],
        diagnostics.max_position[1],
        diagnostics.min_position[2],
        diagnostics.max_position[2],
    );
    println!(
        "bonded clusters: {} (largest {} particles, other sizes {:?})",
        components.len(),
        components.first().copied().unwrap_or(0),
        components.iter().skip(1).take(12).collect::<Vec<_>>()
    );
}

fn bond_components(world: &ParticleWorld) -> Vec<usize> {
    let mut parent: Vec<usize> = (0..world.particles().len()).collect();
    fn find(parent: &mut [usize], mut index: usize) -> usize {
        while parent[index] != index {
            parent[index] = parent[parent[index]];
            index = parent[index];
        }
        index
    }
    for (index, bond) in world.bonds().iter().enumerate() {
        if !world.solver().bond_is_active(index) {
            continue;
        }
        let a = find(&mut parent, bond.owner as usize);
        let b = find(&mut parent, bond.other as usize);
        parent[a] = b;
    }
    let mut sizes = std::collections::BTreeMap::new();
    for index in 0..world.particles().len() {
        let root = find(&mut parent, index);
        *sizes.entry(root).or_insert(0_usize) += 1;
    }
    let mut sizes: Vec<usize> = sizes.into_values().filter(|size| *size > 1).collect();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    sizes
}
