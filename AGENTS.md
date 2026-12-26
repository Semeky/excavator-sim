# AGENTS.md

Операционная инструкция для агентов, работающих с репозиторием **SIMP Engine**.
Пользовательское описание архитектуры, физики и рендера — в [README.md](README.md);
здесь собраны команды, границы модулей и правила, которые легко случайно нарушить.

## Снимок проекта

- Rust, edition 2021, MSRV 1.84 (проверено на stable 1.100.1).
- Workspace из корневого бинарного крейта `simp-engine` версии `0.1.0` и библиотеки
  `simp-particles` версии `0.1.0` в `crates/simp-particles`. Отдельного `lib.rs` у
  `simp-engine` нет.
- Графика: `wgpu 25.0.2` + `winit 0.30.x`; вспомогательные зависимости — `bytemuck`
  и `pollster`. Версии зафиксированы в корневом `Cargo.lock`. CPU-ядро
  `simp-particles` не зависит от `wgpu`; feature `gpu` добавляет `wgpu` и compute-путь.
- Включённые бэкенды `wgpu`: DX12, Metal, Vulkan, GLES и WGSL. `wgpu` подключён
  с `default-features = false`; при изменении списка платформ проверь `Cargo.toml`.
- Текущий срез: собственный рендерер, DEM-частицы (CPU и GPU compute), **связный грунт** —
  разрушаемые упругие связи между частицами, генерация неровного аморфного комка
  (`cohesive_clod`), GPU-гибридная визуализация (3D-комки плотных групп, 2D-билборды
  разреженных зёрен, пыль и крошка удара, отладочные физические сферы, GPU-отсечение и LOD,
  карта теней, визуальная корка), встроенный редактор материалов/симуляции без внешнего
  UI-фреймворка, CPU-ядро твёрдых тел, двусторонняя связь частиц с телами, кинематические
  боксы, фиксированные шаги и FPS-оверлей. Сценария с
  кинематическими стенками в окне нет: связь, кинематические OBB и подвижные/динамические
  контактные тела проверяются тестами и доступны через CPU и GPU API. Экспериментальная
  сцена с ковшом удалена, клавиша **4** не назначена. Режим отображения выбирается
  клавишами **1** (только грунт), **2** (только физические сферы), **3** (грунт и сферы
  вместе); сцены переключаются **F1** (кубы), **F2** (CPU-частицы), **F3** (GPU-частицы).
  ECS, ассет-пайплайна,
  внешней физической библиотеки, UI-фреймворка, звука и сети здесь намеренно нет.
- 150 обычных тестов (94 в `simp-engine`, 56 в `simp-particles`) и 2 больших
  `#[ignore]`-теста (старые свободные кучи CPU 3072 и
  GPU 12 288 частиц без связей). Связный грунт проверяют обычные тесты: единичные пары,
  свободный полёт, удар/сон CPU-комка из 384 частиц и GPU-комка из 512 частиц.
  GPU-тесты создают headless-адаптер, если он есть, и пропускаются без него;
  `cargo test -p simp-particles` без `--features gpu` компилирует только CPU-ядро.
- Ранее в окне Windows 11 с release-сборкой проверялись: падение связного комка с 2.0 м в
  режиме 1 Soil (комки, билборды, пыль и крошка видны в полёте и при ударе), осевшая куча,
  режимы 2 Spheres (только сферы) и 3 Both (грунт и сферы),
  переключение режимов клавишами 1/2/3 и F1/F2/F3, клики
  редактора (пресет, плотность, число частиц, высота, Restart, режимы отображения) и Esc.
  После последнего изменения перехода комка в грунт интерактивное окно не перепроверялось:
  проверены offscreen-кадры реального рендерера 1280×720 (полёт, удар, осевшая куча) и GPU-тесты.
  Linux и macOS не проверялись; не заявляй об их проверке без фактического запуска.
- CI не настроен: все проверки запускай локально.

## Команды

Выполнять из корня репозитория (примеры для PowerShell, синтаксис Cargo одинаков на всех ОС):

```powershell
cargo run --release --locked                                            # приложение, по умолчанию GPU-комок
cargo fmt --all -- --check                                              # форматирование
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --all-features --locked                          # 150 обычных тестов
cargo test --release -p simp-particles --all-features --locked -- --ignored
cargo build --release --locked                                          # release-сборка
cargo run --release -p simp-particles --example clod_bench -- 1024 6 dry_soil
cargo run --release -p simp-particles --features gpu --example gpu_clod_bench -- 2048 6 dry_soil
# старые свободные кучи (без связей):
cargo run --release -p simp-particles --example pile_bench -- 3072 10
cargo run --release -p simp-particles --features gpu --example gpu_bench -- 12288 12
```

- Для автоисправления форматирования: `cargo fmt --all`.
- Используй `--locked`: `Cargo.lock` является частью проекта, вручную его не правь.
  Если зависимость меняется намеренно, дай Cargo обновить lock-файл.
- `cargo run` открывает окно и блокирует терминал до выхода. В headless-окружении
  запуск может быть недоступен; сборка, линт и тесты при этом должны проходить.
- Windows-бинарник release: `target/release/simp-engine.exe`. Каталог `target/`
  игнорируется Git и не является частью исходников.
- Перед пересборкой release закрой запущенный `simp-engine.exe`: Windows не даёт
  перезаписать занятый исполняемый файл.
- GPU-тесты и `gpu_bench` требуют рабочий графический адаптер с compute. При его
  отсутствии unit-тесты помечают GPU-случай как пропущенный, но `gpu_bench` завершится
  ошибкой — не выдавай это за прохождение GPU-проверки.

## Карта кода

| Файл | Что здесь менять |
| --- | --- |
| `src/main.rs` | Точка входа: `EventLoop`, `ControlFlow::Poll`, `run_app`, проброс `AppError` в `main`; подключает интеграционный модуль `coupling`. |
| `src/app.rs` | `SimpApp` и `ApplicationHandler`: окно, клавиши **1/2/3** — только грунт / только сферы / грунт и сферы (живой `display_mode`), **F1/F2/F3** — кубы / CPU-частицы / GPU-частицы (**4** не назначена), **R** — перезапуск частиц, Esc, mouse events для панели редактора, resize/DPI, окклюзия, два `FixedTimestep`, FPS, `SurfaceError`. Режим по умолчанию — GPU-частицы. `shortcut_for_key` централизует раскладку и покрыт unit-тестами. `rebuild_particle_scene` создаёт мир из staged `EditorState::config()`, сбрасывает particle clock и `reset_particle_effects()`; из кубов клавиши 1/2/3 открывают последний использованный backend частиц. |
| `src/editor.rs` | Встроенный редактор: `EditorState`, `SimulationConfig`, `MaterialField` (14 свойств), `SoilPreset`-кнопки, безопасные диапазоны/`sanitize_material`/`material_is_valid`, staged desired/applied, живой `display_mode`, mouse hit-testing/scroll, построение `UiVertex`-оверлея, unit-тесты. Не создаёт GPU-ресурсы и не шагает физику. |
| `src/particle_view.rs` | Общий data-only контракт `ParticleDisplayMode::{Soil (default), Spheres, Both}` с `shortcut_key()` (1/2/3), `label()`, `shows_soil()`, `shows_spheres()`; режимы взаимоисключающие: только грунт, только сферы, оба слоя. Не импортирует физику/wgpu. |
| `src/particles.rs` | `ParticleDemo`: выбор CPU/GPU backend, сборка `cohesive_clod_with_drop_height` из `SimulationConfig` (по умолчанию GPU 2048 частиц, DrySoil, высота 2.0 м), `new_with_bonds`, статичная земля-`RenderBox`, `ParticleRenderSource` для рендера. GPU-мир лежит в `Box`, чтобы не раздувать enum. `GPU_PARTICLE_COUNT=2048` — стартовое число; редактор может задать 256–8192. |
| `src/coupling.rs` | Внутрикрейтовые `CoupledWorld` (CPU DEM) и `CoupledGpuWorld` (GPU DEM): строят `ParticleContactBody` из rigid-тел, шагают DEM, применяют `ParticleBodyImpulse` к динамическим телам и затем шагают `physics::World`; интерактивные окна их не вызывают. |
| `src/sphere.rs` | `sphere_geometry_with`: UV-сфера с настраиваемой тессиляцией для трёх LOD; `rock_geometry`: гранёная икосфера с плоскими нормалями и общей радиальной функцией для трёх LOD. Старые `sphere_geometry` и константы 20×10 оставлены под `cfg(test)`. |
| `src/scene.rs` | Демо-сцена: `World`, три куба, плоскость, цвета, `Scene::render_boxes()`. Здесь меняют стартовые позы и визуальную палитру. |
| `src/renderer.rs` | `wgpu`: surface, adapter/device, depth-текстура и её копия для мягкой пыли, пайплайны кубов и HUD. API: `Renderer::new`, `resize`, `render(&Scene, …)` для кубов, `render_particles(source, boxes, fps, scale, overlay_vertices, display_mode)` и `reset_particle_effects()`. FPS-вершины и overlay редактора пишутся в один UI-vertex buffer и рисуются в HUD-проходе после мира. Вся визуализация частиц делегирована `ParticleGpuRenderer`; здесь общие `InstanceRaw`/vertex-атрибуты и `box_instances`. |
| `src/particle_renderer.rs` | `ParticleGpuRenderer`: PBR-пайплайн и shadow pass, шесть LOD-бакетов с indirect-отсечением, палитра/`ParticleAppearance`, renderer-owned storage для CPU-частиц, кольцевой буфер пыли/предыдущих скоростей. Добавлены GPU-гибрид: spatial hash/классификация/fit и compact комков/билбордов, пайплайны комков/билбордов/крошки и их shadow-варианты; renderer-owned `HybridParamsGpu` (80 Б), `HybridNodeGpu` (24), `ClodInstanceGpu`/`CrumbGpu` (по 80), indirect-счётчики, пул `CRUMB_CAPACITY=1024`; `render_world(..., clear_color, display_mode)` выбирает `shows_soil()`/`shows_spheres()`. Дополнительно строит визуальную высотную «корку»: compute splat медленных частиц и зёрен севших комков в 192×192, heightfield-пайплайн и буферы высот/плотности. Второй compute `settle_surface` сглаживает её в буфере истории `vec4(height, coverage, ...)` (подъём/спад 8 / 2.5 с⁻¹). Комок хранит биты состояния в `HybridNodeGpu.reserved`; `fit_clods` при касании пола или после торможения у пола деактивирует объёмный комок без промежуточного состояния (`HYBRID_LAND_SPEED=0.95`, `HYBRID_LAND_DEPTH=0.75`), а `cull_billboards` не возвращает его зёрна в билборды. `soil_surface_compute` получает `hybrid_nodes` пятым storage-binding и безусловно принимает зёрна севших комков. Держит `ParticleFrameUniform` (592 Б), `SoilSurfaceParams` (48 Б, `motion: [dt, rise, fall, 0]`), `DustParticleGpu` (64) и static assert'ы ABI/indirect. `SoilSurfaceParams.surface.w` — флаг разрешения корки (`soil_surface_ready(effect_time)`, 0.20 с). При reset/hybrid-off чистит `hybrid_nodes` и историю корки. GPU-тесты проверяют классификацию/крошку/режимы, рост capacity и немедленную передачу комка в грунт с сохранением состояния до рестарта; полный гибрид не зависит от флага корки. |
| `src/particle_visuals.rs` | Чистые данные внешности: `MATERIAL_DEFINITIONS` (sand/soil/gravel/stone, включая силу микрорельефа и вкраплений), `ParticleAppearance`, детерминированные `appearance_for_particle` и `material_for_particle`, `DEFAULT_PARTICLE_LOD`, `DUST_CAPACITY=2048`, `MAX_DUST_EMISSIONS_PER_FRAME=48`, `CRUMB_CAPACITY=1024`, `MAX_CRUMB_EMISSIONS_PER_FRAME=28`, перевод палитры из sRGB в линейный `ParticleMaterialGpu`. Не импортирует физику, `wgpu` или renderer. |
| `src/cube.rs` | Процедурный куб: `CubeVertex`, 24 вершины, 36 индексов, плоские нормали, тесты ориентации. |
| `src/math.rs` | `Vec3`, `Quat`, column-major `Mat4`; `look_at_rh`, `perspective_rh`, `from_trs`, `normal_matrix`. Внешней math-библиотеки нет. |
| `src/hud.rs` | `FpsCounter`, `format_fps`, `UiVertex` (`PartialEq`), `build_fps_vertices`, полный ASCII-набор растровых глифов 5×7, `pub(crate)` примитивы `append_text`/`append_rectangle`/`glyph`/`text_width` для редактора; тесты HUD. |
| `src/physics/mod.rs` | `World`, гравитация, шаг симуляции, контактный пайплайн, коррекция позиций, сон островов, интеграционные тесты физики. |
| `src/physics/body.rs` | `RigidBody`: масса, инерция, импульсы, интеграция скорости/позиции/кватерниона, `kinematic_box` (нулевая обратная масса, ненулевые скорость/поза от игры), `apply_contact_impulse`. |
| `src/physics/collider.rs` | `Collider::{Box, Plane}`, `bounding_radius`. |
| `src/physics/collision.rs` | SAT, обрезка граней, `ContactPoint`, `ContactManifold`, детекторы box/box и box/plane. |
| `src/physics/solver.rs` | Последовательные импульсы, трение Кулона, `ContactImpulse` и warm start. |
| `src/physics/timestep.rs` | `FixedTimestep`: аккумулятор, лимиты, тесты частоты. |
| `src/shaders/cube.wgsl` | `Scene`, инстансированные `VertexInput`, `vs_main`, `fs_main`; `include_str!` в `renderer.rs`; WGSL не встраивать в Rust-строки. |
| `src/shaders/particle.wgsl` | Инстансированные PBR-частицы: `vs_main`/`fs_main`/`vs_shadow`. `@group(0)` `ParticleFrame`, `@group(1)` read-only `array<Particle>` + `array<Appearance>`, `@group(2)` depth-текстура тени и comparison sampler. Геометрия приходит из mesh + `u32`-индекса частицы. `clump_lobe`/`clump_surface` строят огибающую объединения 2–4 перекрывающихся сфер по `particle.clump_seed`, поворачивают её кватернионом `particle.orientation`; appearance задаёт размер и эллипсоидальное сжатие. Фрагмент строит локальную 3D-фактуру (пятна, вкрапления, каверны, осевшую пыль) и bump-нормаль через `dpdx`/`dpdy`; свет — GGX + shadow PCF. |
| `src/shaders/particle_cull.wgsl` | Compute-отсечение и LOD: читает префикс `ParticleFrame` (256 байт) и `Particle`/`Appearance`, пишет компактные индексы в `bucket_instances` и атомарно увеличивает `instance_count` в шести `DrawIndirect` (20 байт, как `wgpu::util::DrawIndexedIndirectArgs`). |
| `src/shaders/particle_ground.wgsl` | Инстансированная земля сцены частиц: тот же формат вершин/инстансов, что у кубов, `ParticleFrame`, shadow map + comparison sampler; принимает тени частиц, процедурная вспаханная корка (нормали через `dpdx`/`dpdy`, комья, уплотнения и трещины). `cube.wgsl` не трогает. |
| `src/shaders/soil_surface_compute.wgsl` | Renderer-only compute: `splat_surface` отбирает медленные частицы (`speed < 0.5`) и членов севших комков (по `cluster`-seed и биту 0 в `reserved`) и атомарно splat-ит верх колонки в `192×192` heights/occupancy; `settle_surface` обновляет историю `surface_state: vec4(height, coverage, ...)` экспоненциальным сглаживанием (dt из `SoilSurfaceParams.motion.x`, 0.6..1.8 occupancy). Он читает `hybrid_nodes` пятым binding. Не влияет на DEM. |
| `src/shaders/soil_surface.wgsl` | Renderer-only непрерывная визуальная поверхность кучи по сглаженной истории `surface_state`, PBR-шейдинг с Soil-палитрой, процедурными комьями и тенями частиц. Рисуется между землёй и частицами; после касания объёмный комок уже скрыт, его зёрна приходят сюда. |
| `src/shaders/dust.wgsl` | Compute-эмиссия (`emit_dust`) и интеграция (`integrate_dust`) пыли. Читает `Particle`, предыдущие скорости и `DustState`; пишет read-write `DustParticle[2048]`. Хеш выбора материала обязан совпадать с `particle_visuals::material_for_particle`. |
| `src/shaders/dust_render.wgsl` | Отдельный WGSL-модуль billboard-пыли: read-only `DustParticle`, камерные оси из `ParticleFrame`, доменно-искажённый двухмасштабный шум силуэта и плотности, направленное тонирование, alpha blending и мягкое пересечение по копии scene depth. Отделён от `dust.wgsl`, потому что vertex-stage не может биндить read-write storage. |
| `src/shaders/ui.wgsl` | Проход экранных вершин HUD в NDC; цвета уже линейные. |
| `src/shaders/hybrid_compute.wgsl` | Renderer-only compute гибрида и крошки: `build_hash` (ячейка claim radius, atomic linked lists), `classify_particles` (соседи в 2.6r, плотность ≥3, seed 6.5 %, ближайший seed; переносит `reserved` seed-узла с битами «был в воздухе»/«уже грунт»), `fit_clods` (три прохода по членам: центроид, ковариация, Jacobi-оси, extents ≤7r, средняя скорость и минимальная поверхность; без фиксированного лимита зёрен; при касании пола или торможении у пола по `params.clods.z/w` обновляет `reserved` и деактивирует комок), `compact_clods`, `cull_billboards` (пропускает членов активных и севших комков), `emit_crumbs`, `integrate_crumbs`. Bind groups 0..3: frame+HybridParams; particles/hash/nodes/appearances/clod_instances; clod+billboard lists/indirect; prev velocities/crumb state/pool. Каждый entry point статически использует ≤5 storage — лимит устройства не поднимается. |
| `src/shaders/hybrid_clod.wgsl` | Объёмные комки: деформация LOD0-сферы в бугристый эллипсоид по главным осям и seed, GGX+3×3 PCF, процедурные пятна/вкрапления/впадины/пыль, material из `ParticleFrame.materials`; `vs_main`/`fs_main`/`vs_shadow`. Шейдер не читает состояние оседания и не морфит комок: как только он сел, `fit_clods` убирает его instance из indirect-списка, и комок не рисуется. |
| `src/shaders/hybrid_billboard.wgsl` | Лёгкие 2D-билборды разреженных зёрен: 6 вершин, camera-facing чип с поворотом/аспектом, ragged alpha-cutout, процедурная 2D-фактура и нормаль, тени; read-only particles + appearance. |
| `src/shaders/hybrid_crumbs.wgsl` | Рисование пула крошки: 24-вершинный октаэдр, вращение кватернионом, материал исходного зерна, flat-нормаль, тени/получение теней; пул и состояние читаются как storage. |
| `crates/simp-particles/src/particle.rs` | `Particle` 64 байта: position/radius/velocity/mass @0–28, orientation vec4 @32, angular_velocity @48, clump_seed @60; `Pod/Zeroable`. Кватернион интегрируется из мировой угловой скорости и нормализуется; инерция прокси `0.4·m·r²`, помощь для контактной скорости/энергии. |
| `crates/simp-particles/src/material.rs` | `SoilMaterial` (алиас `ParticleMaterial`) с density, static/dynamic friction, restitution, cohesion (Па), stiffness, damping (доп. доля ζ), rolling_resistance, drag и параметрами связей `bond_modulus`, `bond_tensile_strength`, `bond_compressive_strength`, `bond_shear_strength`, `bond_damping`. Пресеты `SoilPreset::{DrySoil,DrySand,WetSand,Gravel}` и константы `DRY_SOIL/DRY_SAND/WET_SAND/GRAVEL`; `mass_for_radius`, `cohesion_force`, `damping_ratio`, `normal_damping`, `forms_bonds`. |
| `crates/simp-particles/src/bond.rs` | `Bond` (48 байт: owner/other/flags/reserved, rest_local vec3, rest_length, rest_relative quat), `BondStiffness` (круглое сечение `r_b=0.55·min r`, `A`, `I`, `J`, `k_axial=E·A/L`, `k_bend=E·I/L`, `G=E/(2(1+ν))`, `k_twist=G·J/L`, демпферы из `bond_damping`), `create_bonds` по cutoff, `bond_links` (до `MAX_BONDS_PER_PARTICLE=16`), `bond_between` (общая геометрия для упаковки). Владелец — меньший индекс; `rest_local`/`rest_relative` выражены в локальной системе владельца. |
| `crates/simp-particles/src/clod.rs` | `SoilClod`, `cohesive_clod(count, radius, material, floor_height)` (сохраняет 2.0 м) и `cohesive_clod_with_drop_height(count, radius, material, floor_height, drop_height)` (публичный реэкспорт из `lib.rs`): FCC 2.045·r → отбор по неровной границе (пропорции 1.8:0.6:1.3, выступы/впадина/волны, headroom 1.20) → джиттер 0.20·d → 5 циклов встряски 0.28·d + релаксация до 2.02·r → поворот, подъём на floor+radius+drop_height, жёсткое поле скоростей `v_cm+ω×r`, вертикальная скорость 0 (падение из состояния покоя) → связи по 12 FCC-соседям. Детерминирован; `spin_scale=min((1024/count)^(1/3),1)`. Тесты фиксируют старый зазор 2.0 м, новый API (включая 0/0.5/8 м, перенос без изменения формы), отказ NaN/отрицательной высоты и генерацию до 8192 частиц. |
| `crates/simp-particles/src/clump.rs` | `ClumpSphere`, `ClumpShape`, `clump_shape(seed)`, `clump_seed_for_index`; детерминированная 2–4-сферная форма в единичном контактном прокси, общая с WGSL по хэшу (без per-frame буфера). |
| `crates/simp-particles/src/grid.rs` | `SpatialGrid`: hashed linked cells, `rebuild` O(n), `for_each_neighbor` по 27 ячейкам. Хеш и размер клетки должны совпадать с WGSL. |
| `crates/simp-particles/src/collision.rs` | `ParticleCollider::{Plane,Sphere,Aabb,Obb}`, `ObbCollider`, `ParticleContactBody`, `SurfaceContact` с точкой контакта, `ground`, `tray_colliders`; нормаль контакта наружу к частице. `ParticleContactBody::point_velocity` и `inverse_effective_mass` учитывают линейную и угловую скорость/инерцию. |
| `crates/simp-particles/src/solver.rs` | CPU `DemSolver`: нормальная пружина+демпфер, сцепление, статическое/динамическое трение с учётом вращения, rolling resistance, последовательные импульсы, контакты с телами, сон, гравитация. Связи: `accumulate_bond_forces` — осевая пружина/демпфер вдоль линии центров + изгиб/кручение из `quat_log(q_owner⁻¹q_other·rest_rel⁻¹)`; моменты в `bond_torques`; порог по σ_n±σ_b, τ_t; `bond_broken_pending` удаляется после интеграции позиций; `has_active_bond`, `bond_neighbours_quiet`, пробуждение связного кластера BFS, связи со спящим концом — равные/противоположные только для бодрствующего. Публично: `new_with_bonds`, `bonds`, `bond_is_active`, `active_bond_count`, `broken_bond_count`. `step_with_bodies` возвращает `ParticleBodyImpulse`; `step` — обёртка без тел. |
| `crates/simp-particles/src/world.rs` | CPU `ParticleWorld`, `new_with_bonds`, `step_with_bodies`, прокси `bonds`, `active_bond_count`, `broken_bond_count`, диагностика, O(n²) `max_penetration` только для тестов/бенчмарка (не вызывай каждый кадр). |
| `crates/simp-particles/src/gpu.rs` | `GpuParticleWorld`: 5 storage-буферов на стадию (`particles`, `force_records`, `grid_entries`, `state`, read-only `bonds`) + uniform `params`; 12 compute-пайплайнов (добавлены `bond_forces`, `bond_sleep`, `retire_bonds`), 4 Jacobi-прохода трения, до 8 тел, `read_body_impulses`. `new_with_bonds(device,queue,particles,bonds,material,colliders)`; `compute_device_limits(adapter)` поднимает `max_storage_buffers_per_shader_stage` до 5 для всех мест создания device (Renderer, particle_renderer tests, coupling tests, gpu tests, gpu_bench). Диагностика связей: `bond_count`, `read_bond_flags`, `active_bond_count`, `broken_bond_count`; `bond_buffer()` — read-only storage. `bond_links` кладёт N×16 u32-ссылок в state после флагов. |
| `crates/simp-particles/src/gpu/dem.wgsl` | Все compute entry points DEM. ABI `GpuParams` 1920 байт (шапка 96 + 8 `Collider` по 64 + 8 `Body` по 160 + `bond_material: vec4<f32>` @1888 + `bonds: vec4<u32>` @1904), `GridEntry` 16, `Collider` 64, `Body` 160, `Bond` 48 (owner, other, flags, reserved, rest_local vec3@16, rest_length@28, rest_relative vec4@32), `ForceRecord` 48. `material_extra.w = bond_damping`; `bonds.x = bond_count`. `Collider.kind = 3` — OBB. Новая логика: `quat_mul/conj/log`, `has_active_bond`; `bond_forces` (до присоединения к `force_records`, обе стороны читают общие `bonds[link]`; флаг бит0 жив, бит1 «помечена к удалению»; `atomicOr(flag,2)` при превышении прочности); `integrate_velocities` добавляет `force_records.angular * inv_inertia * dt`; `integrate_positions` для связного зерна обновляет quiet timer вместо обычного засыпания; `bond_sleep` засыпает зерно, если свой таймер и таймеры всех живых соседей ≥ `sleep_time` (спящий сосед пропускается), спящая сторона связи служит статической опорой для бодрствующей в `bond_forces`; `retire_bonds` снимает бит0 у флагов `flag&3==3`. `integrate_orientation` обязан интегрировать **мировую** ω слева (как CPU); правое умножение ломает связную модель. `wake_sleepers` не будит связное зерно только потому, что сосед бодрствует — иначе частичный сон вызывает churn. |
| `crates/simp-particles/examples/pile_bench.rs` | Headless CPU-бенчмарк и метрики кучи (по умолчанию 3072 частицы, 10 с, открытый пол). |
| `crates/simp-particles/examples/clod_bench.rs` | Headless CPU-бенчмарк связного комка: `[count] [seconds] [dry_soil|dry_sand|wet_sand|gravel]`, по умолчанию 1024/6 с/dry_soil; печатает энергию, скорости, контакты, живые/оборванные связи, сон, границы, размеры связных кластеров. |
| `crates/simp-particles/examples/gpu_clod_bench.rs` | Headless GPU-бенчмарк связного комка (feature `gpu`): те же аргументы, по умолчанию 2048/6 с/dry_soil; печатает x/y/z-границы, живые/оборванные связи, сон; периодически читает частицы и флаги. |
| `crates/simp-particles/examples/gpu_bench.rs` | Прежний headless GPU-бенчмарк свободного `pour_pile` (12 288 частиц, 12 с); требует feature `gpu`. |
| `README.md` | Пользовательская документация: запуск, физика, рендер, параметры, ручные проверки. Обновляй при изменении поведения. |
| `docs/preview.png` | Реальный кадр 1280×720 release-сборки: осевшая куча в режиме 1 Soil — непрерывный сглаженный грунт и отдельные зёрна-билборды — и панель редактора. |
| `docs/falling.png` | Реальный кадр 1280×720: Soil-комок в полёте, пылевой след, редактор. |
| `docs/dust.png` | Реальный кадр 1280×720: удар, пыль, разлёт и фрагменты, редактор. |
| `docs/spheres.png` | Реальный кадр 1280×720: режим 2 Spheres — только исходные физические сферы на плоской земле, без корки/пыли/комков. |
| `docs/both.png` | Реальный кадр 1280×720: режим 3 Both — сглаженный грунт, билборды, корка и физические сферы вместе. |

Направление зависимостей: `main -> app`; `app -> {particles, editor, particle_view, scene, renderer, hud, physics(timestep)}`;
`particles -> {simp-particles, scene::RenderBox, renderer-wgpu-types}`;
`coupling -> {simp-particles, physics, math}`;
`app -> {editor, particle_view}`; `editor -> {hud, particle_view, simp_particles}` (не `wgpu`);
`renderer -> {scene, cube, hud, math, particle_view, particles::ParticleRenderSource, particle_renderer}`;
`particle_renderer -> {particle_visuals, particle_view, particles::ParticleRenderSource, scene::RenderBox, cube, sphere, math, simp_particles::Particle, renderer-shared-instance-types}`;
`particle_visuals -> bytemuck` и ничего из физики, `wgpu` или рендерера;
`particle_view` — data-only, без зависимостей;
`scene -> {physics, math}`; `physics -> math`. `simp-particles` без feature `gpu` знает
только `std` и `bytemuck`; `gpu` включает optional-зависимость `wgpu`. `pollster` — только
dev-dependency для GPU-примеров и тестов. `app` выбирает backend и шагает его, `renderer`
не шагает физику и не читает GPU-данные на CPU; после пересоздания `ParticleDemo` он вызывает
`reset_particle_effects()`. `ParticleGpuRenderer` читает буфер частиц только как storage и не
изменяет ни позиции, ни скорости. `simp-particles` по-прежнему не знает
о `physics`: интеграционный слой живёт в корневом `coupling.rs` (не встроен в окна) и передаёт
тела как `ParticleContactBody`/`ParticleBodyImpulse`. GPU-путь тоже принимает движущиеся и
динамические тела (до `MAX_GPU_BODIES = 8`), отдаёт их импульсы через
`GpuParticleWorld::read_body_impulses`; `CoupledGpuWorld` применяет их к rigid-миру.
CPU-путь остаётся эталоном и не ограничен числом тел.

## Инварианты и частые ошибки

1. **Заголовок и версия.** `WINDOW_TITLE` в `app.rs` собирается как
   `concat!("SIMP Engine v", env!("CARGO_PKG_VERSION"))`. Формат — название движка и
   версия, сейчас `SIMP Engine v0.1.0`. Для новой версии меняй `version` в
   `Cargo.toml`; не дублируй версию строкой в коде.
2. **Цвет и sRGB.** Фон `#202020`, albedo кубов, плоскости и палитра материалов частиц заданы как
   sRGB-байты; кубы/плоскость переводятся в линейное пространство в `renderer.rs`, палитра
   частиц — в `particle_visuals::particle_materials_gpu()`. Surface обязан быть
   sRGB (`Bgra8UnormSrgb` или `Rgba8UnormSrgb`), шейдеры возвращают линейный цвет. Не
   добавляй ручную gamma-коррекцию в WGSL и не подменяй surface на не-sRGB формат без
   пересмотра всего цветового конвейера. Ожидаемый фон в кадре — ровно `#202020`; нижний
   куб сохраняет светло-серый `#C0C0C0`. `ParticleMaterialGpu` в uniform-блоке уже линейный;
   четыре пресета (песок, земля, гравий, камень) имеют по два линейных цвета. Частицы
   непрозрачны; альфа используется только blending-ом пыли. Цвета HUD передаются в
   HUD-вершины уже линейными.
3. **Математика.** Матрицы хранятся по столбцам и передаются в WGSL без транспонирования.
   `Mat4 * Mat4` означает «правая матрица применяется первой»; кватернион `a * b` так же
   применяет `b`, затем `a`. Камера right-handed, смотрит вдоль локальной `-Z`;
   `perspective_rh` рассчитана на глубину `wgpu` `0..1`, а не OpenGL `-1..1`. Угловая
   скорость и импульсы задаются в мировых осях; ориентация интегрируется слева
   (`delta * orientation`) с нормализацией. Внешнюю math-библиотеку не добавляй.
4. **ABI GPU-структур.** Держи в синхроне Rust и WGSL и статические `assert!` в `renderer.rs`
   и `particle_renderer.rs`:
   - `SceneUniform` / `Scene` — 96 байт: `view_proj = 0`, `light_direction = 64`, `light_color = 80`;
   - `InstanceRaw` — 144 байта: `model = 0` (4 столбца), `normal_matrix = 64` (4 столбца), `albedo = 128`;
   - `CubeVertex` — 24 байта, атрибуты вершин 0–1, stride 24;
   - `UiVertex` — 24 байта: позиция `vec2` (offset 0), цвет `vec4` (offset 8), stride 24.
   - `simp_particles::Particle` — 64 байта: `position` vec3 @0, `radius` @12, `velocity`
     vec3 @16, `mass` @28, `orientation` vec4 @32, `angular_velocity` vec3 @48,
     `clump_seed` u32 @60. Это же `array<Particle>` читают `particle.wgsl`, `dust.wgsl`
     и `particle_cull.wgsl`; все копии структуры в WGSL обязаны иметь те же 64 байта.
   - `ParticleFrameUniform` — 592 байта: `view_proj @0`, `shadow_view_proj @64`,
     `camera_position @128`, `camera_right @144`, `camera_up @160`, `light_direction @176`,
     `light_color @192`, `viewport @208`, `lod @224`, `counts @240`, `projection @256`,
     `materials @272` (4 блока `ParticleMaterialGpu` по 80 байт). Это раскладка
     `ParticleFrame` в WGSL-шейдерах частиц, земли и пыли.
   - `ParticleMaterialGpu` — 80 байт (пять `vec4`: два цвета, PBR, зерно, пыль);
     `pbr.w` — сила bump-рельефа в метрах, `grain.w` — сила знаковых минеральных
     вкраплений; это визуальные данные, а не физический `ParticleMaterial`. Прежние
     `pbr.w`/`grain.w` были зарезервированы, размер и смещения блока не менялись.
     `ParticleAppearance` — 16 байт (`seed`, `material`, `size_scale`, `flatness`, все
     четыре поля по 4 байта); `DrawIndexedIndirectArgs` — 20 байт; `DustParticleGpu` — 64;
     `SoilSurfaceParams` — 48 байт (`grid: vec4<f32>`, `surface: vec4<f32>`,
     `motion: vec4<f32>` = `[dt, rise_rate, fall_rate, 0]`).
   `CUBE_VERTEX_ATTRIBUTES` и `INSTANCE_ATTRIBUTES` — разные массивы; не передавай
   инстансные атрибуты в vertex-layout куба. `light_direction.xyz` направлен **на источник**,
   `light_color.a` — интенсивность, `albedo.rgb` — линейный albedo. ABI частиц описан в
   пунктах 12–15 ниже.
5. **Куб, сцена и нормальная матрица.** `cube::HALF_EXTENT = 0.9` — размер меша;
   физический куб имеет `scene::CUBE_HALF_EXTENT = 0.55` и масштабируется через `scale =
   half_extents / 0.9`. Модель — `Mat4::from_trs(orientation, center, scale)`, нормальная
   матрица — `Mat4::normal_matrix(orientation, scale)` (обратная транспонированная для
   `R * S`); не умножай нормали на модель при неравномерном масштабе. Треугольники куба
   обходятся против часовой стрелки снаружи, включён `Face::Back`, тест в `cube.rs` должен
   ловить перевёрнутый обход. Физическая плоскость проходит через `y = 0`, а видимая плита
   смещена на `-GROUND_HALF_EXTENTS.y`: её верхняя грань обязана совпадать с плоскостью
   (это проверяет тест сцены). При изменении размеров/позы плоскости правь обе стороны.
6. **Порядок проходов и depth.** Rigid-путь `Renderer::render` по-прежнему очищает цвет и
   глубину `1.0`, пишет `Depth32Float` с `Less` и отбрасывает глубину (`StoreOp::Discard`),
   затем HUD идёт вторым проходом с `LoadOp::Load`, без depth-теста и blending. Particle-путь
   (`ParticleGpuRenderer::render_world`) строго такой:
   1. очистить счётчики эмиссии пыли и крошки (первые 4 байта state, курсоры колец
      сохраняются), буферы высот/occupancy корки и головы hybrid-hash; при reset также
      очистить `previous_velocities`, пулы пыли/крошки и `hybrid_nodes` (состояние
      «был в воздухе»/«стал грунтом»); при reset или выключенном hybrid очистить историю корки. Затем один
      compute-проход: `integrate_dust` → (если Soil включён) `integrate_crumbs` →
      `build_hash` → `classify_particles` → `fit_clods` → `compact_clods` →
      `cull_billboards` → `emit_crumbs` → `emit_dust` → (если включены сферы)
      `cull_particles` → (только `Soil`/`Both`) `splat_surface` → `settle_surface`.
      `emit_crumbs` обязан идти до `emit_dust`, пока `previous_velocities` ещё хранит
      прошлый кадр; `cull_particles` не нужен в чистом Soil, а soil-классификация не
      зависит от флага корки. `classify_particles` переносит `reserved` seed-узла,
      `fit_clods` по нему и текущей геометрии решает, стал ли комок грунтом, и
      деактивирует его instance; `cull_billboards` и `splat_surface` видят этот бит
      в том же кадре. `settle_surface` читает raw heights/occupancy этого же кадра и
      обновляет историю после `splat_surface`;
   2. shadow pass: очистить `Depth32Float` 2048×2048 в `1.0`, отрисовать гибридные комки и
      билборды (`Soil`/`Both`) и/или шесть indirect-бакетов физических сфер (`Spheres`/
      `Both`), сохранить карту; крошки тени не отбрасывают;
   3. opaque world pass: очистить цвет и глубину, нарисовать землю, затем только в
      `Soil`/`Both` — визуальную heightfield-корку `soil_surface`, комки, билборды и пул
      крошки; в `Spheres`/`Both` — шесть LOD-бакетов физических сфер. Режим `Spheres` не
      рисует ни корку, ни комки/билборды/крошку/пыль. Глубину сохранить
      (`StoreOp::Store`) для копирования и пыли; корка не входит в shadow map и не влияет
      на DEM;
   4. только в `Soil`/`Both`: `copy_texture_to_texture` всей depth-текстуры в `depth_copy`
      (тот же формат; для depth копируется весь субресурс, `aspect = All`);
   5. только в `Soil`/`Both`: dust pass: `Load` цвета и глубины, depth write выключен,
      сравнение `LessEqual`, blend alpha; мягкое пересечение читает `depth_copy`, а не
      прикреплённую depth-текстуру; после прохода глубина отбрасывается. В `Spheres` dust
      pass и копия глубины пропускаются;
   6. HUD-проход `Load` цвета без depth-теста и без blending: FPS-вершины и overlay
      редактора в одном `ui_vertex_buffer` (вершины редактора строятся в NDC из
      физических пикселей и `scale_factor`, цвета уже линейные).
   Нельзя одновременно прикрепить depth как render attachment и сэмплировать его: для этого
   существует отдельная `depth_copy`; при изменении размера её пересоздают вместе с основной.
   `Face::Back` обязателен для земли, гладких сфер и гранёных камней; все сетки обходятся CCW
   снаружи, тесты `sphere.rs` это проверяют. HUD-текст не должен попадать в world pass. При
   добавлении MSAA, ещё одного полупрозрачного прохода или смене store-op пересмотри копию
   глубины, порядок и `resolve_target`.
7. **Resize и поверхность.** Используются физические пиксели `window.inner_size()`; аспект
   считается из `config.width / config.height`. `Renderer::resize` для любого ненулевого
   размера **всегда** вызывает `surface.configure`, даже если размер не изменился: этот
   путь также восстанавливает поверхность при `SurfaceError::Lost` / `Outdated`. Не
   добавляй ранний выход по равенству размеров. Depth-текстура и её `depth_copy` для мягкой
   пыли пересоздаются только при реальном изменении размера; shadow map 2048×2048
   фиксирована и не зависит от окна. Нулевые размеры (свёрнутое окно) игнорируются. HUD
   пересчитывает NDC из актуальных `config.width/height` и `scale_factor`; не фиксируй
   его в пикселях одного разрешения. В `app.rs` сохраняй обработку `Timeout`/`Other` и
   `OutOfMemory` по текущей схеме.
8. **Fixed Timestep.** У `app.rs` два независимых `FixedTimestep`: твёрдые тела —
   `DEFAULT_FIXED_DT = 1/120` с, максимум 12 шагов и `dt` кадра ≤ 0.1 с; частицы —
   `simp_particles::DEFAULT_STEP_SECONDS = 1/480` с, максимум 16 шагов и `dt` кадра ≤ 0.05 с.
   В активном режиме `advance` вызывает шаг только целыми фиксированными интервалами;
   переключение **F2/F3** пересоздаёт `ParticleDemo` и сбрасывает его аккумулятор. Клавиши
   **1/2/3** только меняют режим отображения и мир не пересоздают. При
   переключении на кубы старый счётчик кубов продолжает с прежнего остатка. Аккумулятор в
   `f64`, лишние целые шаги при упоре в лимит отбрасываются, дробный остаток переносится.
   Не заменяй это на шаг с `frame_dt`: результат станет зависеть от FPS. Для частиц
   480 Гц нужны из-за жёсткости `k = 36 000`; шаг 240 Гц с этими дефолтами непригоден.
   При окклюзии/сворачивании `last_frame = None`; после возврата физика не догоняет скрытое
   время. Непрерывную перерисовку инициирует `about_to_wait` через `request_redraw`, пока
   окно не окклюзировано. Окно создаётся в `resumed`, surface владеет `Arc<Window>`.
9. **Контактные соглашения.** `ContactManifold::normal` всегда направлена от `body_a` к
   `body_b`; `ContactPoint::penetration` неотрицательна. Для box/box SAT проверяет 6 граней
   и 9 векторных произведений рёбер; face-контакты получают до 4 точек обрезкой падающей
   грани, edge-контакты — одну. Не теряй нормализацию нормалей/кватернионов и не меняй
   ориентацию нормали в одном месте без парного изменения в решателе и тестах. Контактный
   допуск `0.003` м намеренно держит покоящиеся контакты живыми между шагами.
10. **Решатель, коррекция и сон.** `physics/solver.rs` накапливает нормальный и касательный
    импульсы, ограничивает нормальный снизу нулём и трение — конусом `μ * J_n`. Warm start
    сопоставляет прошлые импульсы по паре тел, близости точки (0.05 м) и направлению нормали
    (dot ≥ 0.9); не отключай его и не разрешай применять импульс к чужому телу. Коррекция
    позиций идёт после интегрирования и не должна менять скорости. Сон — свойство целого
    острова связанных контактами тел: все бодрствующие динамические тела острова должны
    одновременно быть медленными и опорными 0.6 с, после чего все вместе обнуляются и
    засыпают. Не возвращай поштучное усыпление — нижний куб заснёт раньше верхнего и будет
    разбужен соседом. `wake()` сбрасывает таймер только при переходе из сна в бодрствование;
    контакт с уже бодрствующим телом не должен обнулять накопленный таймер. Контакты,
    найденные при коррекции, тоже будят спящие тела. Спящие тела не интегрируются, а пары
    двух спящих/статических тел не порождают контактов.
11. **Параметры физики.** По умолчанию: гравитация `(0, -9.81, 0)`, 16 итераций скоростей,
    4 итерации коррекции (доля 0.5, slop 0.001), трение куба 0.7 / плоскости 0.85,
    упругость куба 0.05 / плоскости 0.0, порог упругости 0.8 м/с, демпфирование 0.04/0.12,
    сон при скоростях < 0.08 (м/с и рад/с) в течение 0.6 с. Меняя эти числа или стартовые
    позы в `scene.rs`, перепроверь тесты сцены (`demo_cubes_tumble_down_and_finish_in_a_sleeping_stack`)
    и физики: стопка должна сходиться, засыпать и не дрейфовать. Для демо уже были случаи
    устойчивого «дрожания» при некоторых сочетаниях высоты/вращения; не считай, что любой
    набор стартовых условий автоматически заснёт. Тесты детерминированы при одинаковых шагах.
12. **ABI и сетка GPU-частиц.** В `crates/simp-particles/src/gpu.rs` держи Rust-структуры
    в точном соответствии с `gpu/dem.wgsl`; для `GpuParams`, `GpuCollider`, `GpuBody`,
    `GridEntry` есть статические `assert!` по размеру и смещению.
    - `GpuParams` — 1920 байт: шесть `vec4<f32>` (96 байт: gravity_dt, grid, counts,
      material, sleep, material_extra), `colliders: Collider[8]` (512 байт, offset 96)
      и `bodies: Body[8]` (1280 байт, offset 608), затем `bond_material: vec4<f32>` @1888
      (`[bond_modulus, tensile, compressive, shear]`) и `bonds: vec4<u32>` @1904
      (`x = bond_count`). `material = [stiffness, μ_s, μ_d, ζ]`;
      `material_extra = [cohesion Pa, rolling resistance, linear drag, bond_damping]`;
      `grid.z/w` свободны. `GpuCollider` — 64 байта: `kind`
      (0 плоскость, 1 сфера, 2 AABB, 3 OBB), `primary` (нормаль или центр), `shape`
      (offset/радиус/полуразмеры), `frame` (кватернион OBB `[x, y, z, w]`, для остальных
      форм ноль). В GPU-путь помещается не больше `MAX_GPU_COLLIDERS = 8` статических
      коллайдеров; CPU-путь число не ограничивает. Статические коллайдеры неподвижны:
      ветви `compute_forces`/`friction_pass` считают их скорость нулевой.
    - `GpuBody` — 160 байт: вложенный `Collider`, затем `center_of_mass: vec4`
      (xyz — центр масс, w — обратная масса), `linear_velocity`, `angular_velocity` и три
      столбца `inverse_inertia_x/y/z` мировой обратной инерции (w не используется). Это
      до `MAX_GPU_BODIES = 8` подвижных/динамических тел; они лежат в том же uniform-блоке,
      без дополнительного storage-буфера. `counts.w` — теперь число тел (`body_count`), а
      не число friction-проходов: их задаёт Rust-константа `FRICTION_PASSES`. Для
      кинематического тела `inverse_mass == 0` и нулевая обратная инерция, но ненулевые
      скорости. Не путай `GpuBody` со статическим `Collider` и не выдавай лимит 8 за
      поддержку произвольного числа тел: CPU-путь по-прежнему без лимита.
    - `GridEntry` в WGSL — **четыре скалярных поля** `next, cell_x, cell_y, cell_z`, всего
      16 байт. Не заменяй их на `vec3<i32>` после `next`: WGSL выровняет `vec3` по 16
      байтам, структура станет 32 байта, буферы разъедутся, сетка начнёт терять контакты.
    - `ForceRecord` — 48 байт: `force: vec4`, `previous_velocity: vec4` и
      `angular: vec4` (staged delta угловой скорости). До интегрирования `force.xyz` —
      сумма нормальных сил, `force.w` — флаг контакта. После нормального интегрирования
      `force.xyz` становится дельтой линейной скорости трения, `angular.xyz` — дельтой
      угловой; обе применяет `apply_friction`. `previous_velocity` сохраняет скорость до
      шага. Не перезаписывай её.
    - `state: array<atomic<u32>>`: сначала `table_size` слотов голов (битовые шаблоны
      `i32`, пустая голова — `-1`/`0xffffffff`), затем `N` флагов сна, затем `N` таймеров
      покоя, хранимых как биты `f32`, затем `MAX_GPU_BODIES * 16 = 128` слов импульсов тел,
      затем `bond_count` атомарных флагов связей (бит0 — жива, бит1 — помечена к удалению),
      затем `N * MAX_BONDS_PER_PARTICLE` (`N*16`) слов таблицы ссылок: u32-индекс связи или
      `INVALID_BOND = u32::MAX`. `bond_active_base() = table_size + 2*N + 128`,
      `bond_link_base() = bond_active_base() + bond_count`; `bond_links` в Rust обязан
      совпадать с этим порядком. `read_bond_flags` читает `bond_count` слов с
      `bond_active_base()`.
      Пути: `[0, table_size)` головы, `table_size + i` сон,
      `table_size + N + i` таймер, `body_state_base(i) = table_size + 2*N + i*16`.
      В блоке тела: `normal_linear = 0..2`, `normal_angular = 3..5`,
      `friction_linear = 6..8`, `friction_angular = 9..11`, `contact_count = 12`.
      Импульсы — integer-atomicAdd в фиксированной точке с масштабом 16384 (1/16384 Н·с);
      знак хранится как битовый шаблон `i32`; это делает сумму детерминированной.
      `clear_grid` очищает только головы, `clear_body_state` — блоки тел. Не смещай
      границы: `read_sleep_flags` читает префикс `table_size + 2*N`.
    - Compute bind group: 0 `particles` RW, 1 `force_records` RW, 2 `grid_entries` RW,
      3 `state` RW atomic, 4 `params` uniform, 5 `bonds` read-only storage (48-байтный `Bond`).
      Это **5 storage-buffer** на стадию (`REQUIRED_STORAGE_BUFFERS_PER_SHADER_STAGE`);
      `downlevel_defaults` даёт 4, поэтому device limits везде запрашиваются через
      `simp_particles::gpu::compute_device_limits(&adapter)` (Renderer, particle_renderer
      tests, coupling tests, gpu.rs tests, gpu_bench). Если добавляешь ещё буфер — подними
      лимит там же и проверь адаптер. `bond_material`/`bonds` — хвост `GpuParams`, Rust
      `assert!` проверяет 1888/1904/1920.
    - `table_size = next_power_of_two(max(4*N, 64))`, размер клетки
      `max(2 * max_radius * 1.001, 0.01)`. `cell_hash` в `grid.rs` и `dem.wgsl` обязан
      совпадать побитово. При обходе 27 ячеек сравнивай `entry_cell == probe_cell`, а не
      только разницу координат: один хеш-слот может встретиться в нескольких пробах, и
      иначе частицы вернутся дважды.
13. **DEM-силы, трение и сон.** Для пары `pair_normal(i, j)` нормаль направлена от `i` к
    `j`; сила на `i` равна `-normal * F_n`, на `j` — `+normal * F_n`. У статического
    контакта `SurfaceContact.normal` направлена из твёрдого тела к частице, сила на
    частицу — `+normal * F_n`. Для пары `F_n = max(0, k*δ - c*v_n) + cohesion*π*min(r_i,r_j)²`;
    `c = 2ζ√(k*m*)`, `ζ = min(1, ζ_restitution + damping)`; знак `v_n`:
    положительная — частицы разделяются. Сцепление действует только на пару частиц, не на
    статический пол и тела. CPU считает пару один раз и применяет равные и
    противоположные силы; GPU каждая частица считает свою реакцию сама. Спящий сосед —
    неподвижная опора для бодрствующей частицы (её скорость ноль, приведённая масса равна
    массе бодрствующей); пара двух спящих не считается.
    Частицы имеют мировую угловую скорость и кватернион ориентации; инерция контактного
    прокси `I = 0.4*m*r²`. Трение считается по скорости точки контакта `v + ω×r`: в
    обратную эффективную массу входит `|r×t|²/I`, импульс создаёт момент `r×J`. Если
    импульс для полной остановки скольжения ≤ `μ_s*J_n`, используется он, иначе
    `μ_d*J_n` в направлении скольжения. Rolling resistance — ограниченный момент
    `μ_r*R_eff*J_n`, гасящий относительное вращение (включая кручение вокруг нормали),
    чтобы клампы не крутились вечно; для контактов с rigid-телами этот момент пока не
    реализован. Сон проверяет `|v| < sleep_speed` и `|ω|*r < 2*sleep_speed` и обнуляет обе скорости.
    CPU-трение — последовательные импульсы Гаусса—Зейделя: после каждого контакта скорости
    сразу обновляются. GPU-трение — четыре Jacobi-прохода с релаксацией 0.5: `friction_pass`
    читает текущие скорости частиц и **должен брать нормальную силу из `ForceRecord`**, а
    не пересчитывать пружину по уже изменившимся нормальным скоростям; дельты пишутся в
    `force.xyz` и `angular.xyz` и применяются отдельным dispatch `apply_friction`. Бюджет
    `J_n` в каждом проходе умножается на `sleep.w` (релаксацию), иначе четыре прохода
    превысили бы предел Кулона в два раза; дельты тоже умножаются на релаксацию. Нельзя
    писать скорость соседа из `friction_pass`: это гонка между workgroup. Явный GPU-порядок:
    `clear_grid → clear_body_state → build_grid → wake_sleepers → compute_forces →
    bond_forces → integrate_velocities → (friction_pass → apply_friction) × 4 →
    integrate_positions → bond_sleep → retire_bonds`. `bond_forces` добавляет силы/моменты
    в `force_records[index]` (поле `angular.xyz` до первого `friction_pass` хранит момент
    связей; `integrate_velocities` обязан его применить), `retire_bonds` снимает бит0 у
    `flag&3==3`; `bond_sleep` идёт после обновления таймеров в `integrate_positions`.
    Для тел `compute_forces` использует скорость материала на начало шага
    (`body_point_velocity`), накапливает нормальные реакции в `normal_*`-слова и считает
    `contact_count`. `friction_pass` использует `body_post_normal_point_velocity` —
    скорость тела с уже накопленными **нормальными** реакциями, но без трения текущего
    прохода, — и добавляет равные противоположные касательные импульсы в `friction_*`.
    Не читай `friction_*` внутри того же `friction_pass`: это гонка между invocation.
    `read_body_impulses` (Rust) суммирует normal + friction и возвращает
    `ParticleBodyImpulse`, `contact_count` берёт из слова 12. `clear_body_state` обязателен
    каждый шаг до `compute_forces`.
    Сон: `DEFAULT_SLEEP_SPEED = 0.06` м/с, `DEFAULT_SLEEP_TIME = 0.5` с, порог пробуждения
    соседом — `2 * sleep_speed = 0.12`; опирающаяся частица ниже порога копит время, по
    достижении — линейная и угловая скорость в ноль, `asleep = 1`; пробуждение учитывает
    и скорость вращения соседа `|ω|*r`. Спящие не интегрируются и не порождают
    пару с другими спящими; быстрый бодрствующий сосед будит через `wake_sleepers`.
    Не заменяй `previous_velocity` или последовательное CPU-трение на «просто скорость
    после шага»: это уже приводило к росту энергии на ударе и потере устойчивости кучи.
14. **Связь частиц с телами.** `ParticleContactBody` в `simp-particles` — это OBB/плоскость
    (или другая форма), центр масс, линейная и угловая скорость, обратная масса и
    column-major мировая обратная инерция. `SurfaceContact.normal` всегда наружу к частице,
    `SurfaceContact.point` — точка на поверхности тела. Скорость материала в точке:
    `v + ω × (point − center_of_mass)`. Обратная эффективная масса вдоль направления `d`:
    `inv_mass + (r × d)^T I⁻¹ (r × d)`; используй её и в нормальной пружине, и в трении.
    Реакция на нормальную силу — `−n·Fₙ·dt` в точке контакта, момент — `r × J`; реакция на
    трение — `+Jₜ` в точке контакта. Реакции тела обновляют его временные скорости в том же
    шаге, чтобы несколько частиц не применяли независимо завышенные импульсы; сумма за шаг
    возвращается в `DemSolver::body_impulses`/`ParticleBodyImpulse`. Нормальная и касательная
    реакции частицы и тела обязаны быть равны и противоположны по импульсу и моменту — не
    применяй импульс к кинематическому/статическому телу (`inverse_mass == 0`).
    `CoupledWorld::step` — порядок связи для CPU: скрипт выставляет позы и скорости
    кинематических тел на конец шага; из всех rigid-тел строятся `ParticleContactBody`;
    `ParticleWorld::step_with_bodies`; импульсы применяются к динамическим телам; затем
    `physics::World::step` решает контакты тел и интегрирует их. `CoupledGpuWorld::step`
    повторяет тот же порядок для GPU: `GpuParticleWorld::step_with_bodies` загружает тела
    в uniform, `read_body_impulses` синхронно читает маленький буфер реакций, импульсы
    применяются к динамическим телам, затем шагает `physics::World`. Он принимает не больше
    `MAX_GPU_BODIES = 8` rigid-тел (в том числе неподвижных, если они переданы как тела), а
    неограниченный CPU-путь остаётся эталоном. Для GPU-тел нормальные реакции считаются
    одновременно от скоростей на начало шага и суммируются в фиксированной точке; не
    выдавай это за последовательный CPU-порядок. Кинематический
    `RigidBody::kinematic_box` имеет `kinematic = true`, `inv_mass = 0`, `awake = true`:
    `World::step` не интегрирует его позу, а скрипт обязан задавать позицию, ориентацию,
    `linear_velocity` и `angular_velocity` до шага. Не заменяй скорость кинематического тела
    нулём в контактном решателе и не разрешай частицам его двигать. Спящую частицу будит
    тело с ненулевой скоростью материала в точке контакта; статическая опора — нет.
    Ориентированные боксы на GPU поддерживаются и как статические коллайдеры, и как
    подвижные/динамические контактные тела (см. пункт 12). `CoupledWorld`,
    `CoupledGpuWorld`, `GpuParticleWorld::set_bodies/step_with_bodies/read_body_impulses` и
    кинематические хелперы остаются в сборке как внутрикрейтовый API, хотя встроенные сцены
    их пока не вызывают; поэтому `coupling` подключён с `#[allow(dead_code)]`, а
    `kinematic_box` — с точечным `#[allow(dead_code)]`. Не удаляй эту функциональность
    вместе с тестами. Экспериментальная сцена с ковшом удалена: отдельных bucket-модулей,
    тестов, кадров и горячей клавиши нет; не возвращай их без явного запроса.
15. **Параметры частиц и критерий готовности.** `SoilMaterial::DRY_SOIL` (алиас
    `ParticleMaterial`): density 1600, static_friction 0.55, dynamic_friction 0.38,
    restitution 0.02, cohesion 120 Па, stiffness 36 000 Н/м, damping 0.04,
    rolling_resistance 0.18, linear_drag 0.02, `bond_modulus` 2.0e6 Па,
    `bond_tensile_strength` 70 000 Па, `bond_compressive_strength` 280 000 Па,
    `bond_shear_strength` 35 000 Па, `bond_damping` 0.30. Пресеты: `DRY_SAND`
    (0.35 МПа, 8/30/4 кПа, 0.25), `WET_SAND` (2.0 МПа, 90/360/45 кПа, 0.30), `GRAVEL`
    (связей нет, `forms_bonds()==false`) — `SoilPreset::ALL`; плотность/сцепление/трение/
    жёсткость/ζ и прочность связей различаются, визуальная палитра от них не зависит.
    Шаг 480 Гц, до 16 шагов, `dt` кадра ≤ 0.05 с; шаг 240 Гц с этой жёсткостью непригоден.
    Демо: **GPU 2048 частиц (10 655 связей), CPU 1024 (5121 связь)**, радиус 0.065 м,
    открытый пол `ground(0.0)`, `DRY_SOIL`. 2048 выбран потому, что 12 288-й комок того же
    радиуса в 12 раз тяжелее и его обломки разлетаются вне кучи; не возвращай 12k в демо
    без пересмотра масштаба/энергии/материала. После изменения k, трения, радиуса, числа
    частиц/связей, геометрии/подброса комка, модуля/прочности связей или порогов сна
    перезапусти:
    - `cargo run --release -p simp-particles --example clod_bench -- 1024 6 dry_soil`;
    - `cargo run --release -p simp-particles --features gpu --example gpu_clod_bench -- 2048 6 dry_soil`;
    - `cargo test --workspace --all-features --locked` (включая CPU/GPU-тесты связного удара);
    - `cargo test --release -p simp-particles --all-features --locked -- --ignored`;
    - прежние `pile_bench`/`gpu_bench -- 12288 12` — только для свободной кучи без связей;
    - тесты связи (`coupling::tests`, `solver::tests` про тела) при изменении контактной модели.
    Два больших `#[ignore]`-теста по-прежнему требуют: через 6 с все частицы свободной кучи
    спят (CPU 3072, GPU 12 288), скорости ноль, куча не расплющена; CPU-тест проверяет max
    penetration < 0.02 и `y > 0.05`, GPU-тест — `y > 0.04`. Ориентиры связного комка в
    README: GPU 5.17× realtime (1.161 с на 6 с, все спят к 6 с, живых связей 591 из 10655,
    пятно ≈13.7×13.2 м, верхняя граница частиц ≈0.38 м), CPU 3.37× realtime (1.783 с на 6 с,
    все спят к 6 с, живых связей 262 из 5121, 98 кластеров, крупнейший 12 частиц).
    Высокий старт 2.0 м даёт более сильный удар: у CPU-регрессии из 384 частиц ширина
    и глубина кучи остаются в пределах 13 м, поэтому её предел поднят с 10 до 13 м. GPU-замер
    включает периодические readback-и; CPU 3072 не real-time. Если меняешь число тестов,
    обнови README/AGENTS.
16. **Границы, ошибки и безопасность.** Не добавляй ECS, ассет-пайплайн, внешнюю физику,
    UI-фреймворк, логирование, `glam`, `anyhow` и другие библиотеки «на будущее»: для среза
    достаточно текущих зависимостей. Новую зависимость добавляй только при реальной
    необходимости, с обновлением `Cargo.toml` и `Cargo.lock`. Проект полностью safe Rust —
    не вводи `unsafe` без обоснования. Ошибки инициализации окна/адаптера/устройства/surface
    возвращаются через `AppError` в `main`; не глотай их и не заменяй на `unwrap()`.
    `Renderer::render` возвращает `wgpu::SurfaceError`, а политику восстановления применяет
    `app.rs`. `SimpApp::take_fatal_error` должен оставаться рабочим.
17. **Particle Renderer: внешний вид не является физикой.** `ParticleGpuRenderer` читает
    `ParticleRenderSource` только как read-only storage; DEM-мир ничего не знает о
    `particle_visuals`, палитре, LOD, тенях и пыли. Не переноси `Appearance`, материалы или
    эффекты в `crates/simp-particles` и не меняй буфер частиц из render-кода.
    - **Палитра и внешность.** `particle_visuals.rs` — единственное место для цветов,
      roughness/metallic, диапазонов размера и распределения материалов. Это визуальные
      пресеты, а не `ParticleMaterial` DEM. `material_for_particle` (доли 24/44/23/9 %),
      `mix32` и пороги обязаны бит-в-бит совпадать с `dust.wgsl`; тест фиксирует опорные
      значения. `appearance_for_particle` детерминирован по индексу; `size_scale ≤ 1`,
      `flatness` и все оси эллипсоида ≤ 1, радиус `rock_geometry` ≤ 1 — визуал не должен
      раздувать сферу физического контакта. `appearance_buffer` индексируется исходным
      номером частицы, а не номером слота в LOD-бакете. Геометрия клампа в
      `particle.wgsl`: 2–4 перекрывающихся сферы, все внутри единичного
      прокси (2–4 сферы по `particle.clump_seed`, не по индексу appearance). Алгоритм
      `clump_shape` в `clump.rs` и `clump_lobe`/`clump_surface` в WGSL обязаны совпадать
      по хэшам/слотам/константам; seed в `appearance_for_particle` равен
      `clump_seed_for_index`, но форма читает `particle.clump_seed`. Поворот — из
      `particle.orientation`, а не из статического seed-угла. Радиальная поправка песка/
      земли только внутрь, ≤1, локальна; нормали — конечные разности той же функции.
      Визуальная высотная корка в `soil_surface*.wgsl` — отдельный слой: `192×192`,
      half-extent 4.6 м, splat частиц со скоростью <0.5 и всех зёрен севших комков,
      occupancy порог smoothstep(0.6,1.8); `SOIL_SURFACE_TOP_FRACTION=0.15`, параметры в
      `SoilSurfaceParams`, heights/occupancy очищаются каждый кадр, `clear` идёт до compute.
      Сырой splat сразу сглаживается `settle_surface` в отдельной истории
      `surface_state: vec4(height, coverage, target_coverage, 0)` (подъём/спад 8 / 2.5 с⁻¹,
      dt в `motion.x`), а `soil_surface.wgsl` читает уже историю. `surface.w` — 0/1-флаг:
      `splat_surface` выходит, пока `soil_surface_ready(effect_time)` ложно, то есть до
      0.20 с после reset. Это защищает только начальную неподвижную позу комка в воздухе;
      к удару (даже при минимальной высоте 0.5 м, ~0.32 с) корка уже готова принять зёрна коснувшегося комка, даже пока
      их скорость выше 0.5 м/с. Сглаживание относится только к самому грунту: объёмные
      комки в нём не участвуют и не морфят. История очищается при reset и при
      выключенном hybrid (`Spheres`), raw heights/occupancy — всегда. Тест
      `soil_surface_starts_before_impact_instead_of_popping_in_later` фиксирует короткий
      порог, `visual_soil_surface_is_populated_by_slow_settled_grains` проверяет compute.
      Не добавляй корке физический контакт и не считай её поверхностью DEM. Цвета,
      roughness/metallic, `relief_strength`
      и `speckle_strength` задаются только в `particle_visuals.rs` и передаются через
      `ParticleMaterialGpu`; не дублируй эти пресеты константами в шейдере.
    - **Фактура зерна.** `particle.wgsl` строит высоту/альбедо/вкрапления из локальных
      координат и `seed` (3D value noise трёх масштабов и хеш ячеек для вкраплений), поэтому
      рисунок движется вместе с падающим зерном. Bump-нормаль получается из `dpdx`/`dpdy`
      высоты и производных мирового положения; ограничивай градиент, чтобы не ломать
      освещение на силуэтах. Верхние грани получают тонкий слой `dust`-цвета; это только
      внешний вид, не физическая масса/влажность. `VertexOutput` использует `flat`-интерполяцию
      `u32` seed и локальную позицию детали; меняешь интерфейс — правь обе стадии и shadow.
    - **Отсечение, LOD и indirect.** `particle_cull.wgsl` — единственное место, которое
      раскладывает частицы по бакетам `bucket = lod * 2 + family`, где family 0 — гладкая
      сфера (песок/земля), 1 — гранёный камень (гравий/камень). Пороговые радиусы:
      7.2 / 5.4 / 0.35 px; для сфер LOD 0/1/2 это 20×10, 12×6 и 8×4 сегментов, для камня —
      подразделения икосферы 2/1/0. Держи `SPHERE_LOD_SEGMENTS`, порядок `mesh_buffers` и
      порядок `indirect_template` согласованными; stride indirect-записи — 20 байт.
      `bucket_indirect_buffer` одновременно `INDIRECT | STORAGE`: CPU перед каждым кадром
      пишет шаблон с `instance_count = 0`, GPU атомарно увеличивает счётчики. Индексация
      `bucket_instances` и срезы vertex buffer идут с шагом **активного** `counts.x`, а не
      capacity буфера: CPU-хранилище может быть больше числа частиц. Для видимых частиц
      рисуются ровно шесть `draw_indexed_indirect`, без per-frame readback.
    - **Тени.** Карта 2048×2048 `Depth32Float` рендерит в shadow pass гибридные комки и
      билборды (`clod_shadow_pipeline`/`billboard_shadow_pipeline`) и/или шесть бакетов
      физических сфер с `ParticleFrame::shadow_view_proj`; земля, корка, комки, билборды и
      крошки получают её через comparison sampler (3×3 PCF, bias 0.0018 плюс normal offset).
      Свет частиц — `(-0.45, 0.88, 0.42)` с интенсивностью 1.75, камера и ортобокс ±6.5 м
      вокруг кучи — константы `particle_renderer.rs`. Меняя камеру, свет, высоту/разброс
      кучи или ортобокс, перепроверь край карты тени; при необходимости правь `SHADOW_*` и
      `SHADOW_DEPTH_BIAS`. Shadow pipeline использует те же PBR-меши/процедурные вершины, но
      отдельный `vs_shadow`; HUD и `cube.wgsl` в него не входят. Крошки не отбрасывают тени.
    - **Пыль.** `prev_velocity` — renderer-owned история скоростей, `dust_particles` — кольцо
      из `DUST_CAPACITY = 2048` записей по 64 байта. В первом кадре после сброса
      (`frame_counter == 0`) `emit_dust` только записывает текущие скорости и не эмитит;
      иначе после reset получился бы ложный залп. Каждый кадр очищается только
      `emitted_this_frame` (4 байта в начале `dust_state`); `cursor` должен переживать кадры,
      иначе перезаписывался бы один слот. Бюджет эмиссии и вместимость передаются в
      `counts.y/z` из Rust (`MAX_DUST_EMISSIONS_PER_FRAME = 48`, `DUST_CAPACITY = 2048`);
      не дублируй их в WGSL. `app.rs` обязан вызывать `renderer.reset_particle_effects()`
      после создания нового `ParticleDemo` (и при первом запуске); смена числа частиц также
      включает сброс. `integrate_dust` использует renderer-время кадра ≤ 0.05 с, а не шаг DEM.
      Billboards — полупрозрачный проход без записи глубины; мягкое пересечение читает
      `depth_copy`. `dust.wgsl` (read-write storage, compute) и `dust_render.wgsl`
      (read-only storage, vertex + fragment) обязаны оставаться раздельными: wgpu не даёт
      vertex-stage биндить read-write storage и проверяет layout по фактическим binding'ам.
      В `dust_render.wgsl` альфа-маска — доменно-искажённый шум силуэта/плотности, а не
      ровный радиальный градиент; тон эмиссии в `dust.wgsl` преимущественно берётся из
      светлого `material.dust.rgb`. Число billboard'ов, бюджет и кольцо не меняй без
      пересмотра тестов и документации.
    - **Гибрид и `ParticleDisplayMode`.** `particle_view.rs` — единственный общий контракт
      режима: `Soil` (по умолчанию, клавиша 1, только грунт: комки/билборды, корка, пыль
      и крошка), `Spheres` (клавиша 2, только исходные PBR-меши на земле; без корки,
      комков/билбордов, крошки и пыли), `Both` (клавиша 3, грунт и сферы вместе).
      `ParticleGpuRenderer::render_world(..., display_mode)` и
      `Renderer::render_particles(..., overlay_vertices, display_mode)` — точки передачи
      режима; `app.rs`/редактор не должны знать о пайплайнах. Гибрид полностью
      renderer-owned: `hybrid_compute.wgsl` читает только актуальный буфер частиц, строит
      spatial hash (ячейка/claim radius 5.5·r), считает соседей в 2.6·r, выбирает плотные
      зёрна (≥3 соседа) и seed-центры (6.5 %, хэш от индекса), закрепляет плотных соседей
      за ближайшим seed в пределах 5.5·r, строит по ковариации/главным осям эллипсоид
      (все закреплённые зёрна, без фиксированного лимита; полуоси ≤7·r) и компактит комки/билборды в раздельные indirect-счётчики.
      Плотное зерно без активного seed-комка обязано остаться билбордом; участники
      активного комка скрыты внутри его объёма, а участники севшего комка уходят в
      высотную корку и не возвращаются в билборды. Сумма покрытия физических частиц
      сохраняется: активный комок / корка / билборд. Всё пересчитывается каждый кадр:
      никакого CPU readback и никакого ожидания готовой корки для классификации.
      Переход комка в грунт — чисто визуальный и без промежуточного состояния:
      `classify_particles` переносит `reserved` seed-узла (бит 0 — уже грунт, бит 1 — был
      в воздухе); `fit_clods` видит касание пола (низ зёрен в пределах 0.18·r), либо
      после быстрого полёта среднюю скорость не выше `HYBRID_LAND_SPEED=0.95` м/с при
      низе не выше `HYBRID_LAND_DEPTH=0.75` м, выставляет бит 0 и пишет
      неактивный `ClodInstance` (identity.w=0) в тот же кадр. `cull_billboards` пропускает
      участников активного или севшего комка; `soil_surface_compute` безусловно splat-ит
      участников севшего комка (через `cluster` и `reserved` seed-узла). `hybrid_clod.wgsl`
      больше не читает состояние и не деформирует/перекрашивает/гасит тень постепенно:
      комок либо целиком нарисован и отбрасывает тень, либо убран из indirect-списка.
      `reserved` сбрасывается при рестарте (и для seed вне плотного кластера). Состояние
      «стал грунтом» после посадки сохраняется до перезапуска.
      Гиблидные пайплайны берут те же материал/seed/палитру из `ParticleAppearance` и
      `ParticleFrame.materials`, что и физические сферы. Радиусы классификации подобраны
      под демо-радиус 0.065 м; при смене радиуса/масштаба пересматривай константы и тесты.
      Bind groups гибрида: 0 — frame+HybridParams (80 Б, собственный uniform), 1 — particles/
      hash/nodes/appearances/clod_instances, 2 — clod+billboard lists/indirect, 3 — prev
      velocities/crumb state/pool. Каждый entry point статически использует ≤5 storage, ≤4
      bind groups; не добавляй пятый group или шестой storage без пересмотра
      `compute_device_limits` и всех мест создания device. Новые GPU-буферы растут вместе с
      `ensure_hybrid_capacity`; `reset_effects` обязан очищать и их счётчики/пул.
    - **Крошка удара.** `CRUMB_CAPACITY=1024`, `CRUMB_GRAVITY=7.5`, `CRUMB_DRAG=0.9`,
      `CRUMB_RESTITUTION=0.32`, `CRUMB_FLOOR_FRICTION=0.28`, `MAX_CRUMB_EMISSIONS_PER_FRAME=28`
      — renderer-only пул 80-байтных записей. Эмиссия идёт по `|v−prev_v|>0.8 м/с`, до 28
      за кадр, до `emit_dust`; интеграция — по renderer-dt ≤0.05 с, с полом/отскоком/
      вращением; при reset `crumb_state` и пул очищаются. Крошки не читаются физикой и не
      меняют DEM; это не замена физическим частицам.
    - **Лимиты и тесты.** В `cull_particles` и `emit_dust` ровно по 4 storage-buffer на
      compute-stage — это предел `downlevel_defaults`; не добавляй туда пятый без поднятия
      лимита везде. Группы bind'ов пересоздаются на кадр намеренно: так CPU и GPU источник
      частиц идут одним путём. `ParticleFrameUniform` — 592 байта, cull читает его префикс
      до `counts` (256 байт), ground использует эквивалентный массив из 20 `vec4`; меняешь
      поля — правь все WGSL-копии и asserts. `HybridParamsGpu` — 80 байт
      (`grid: [claim, 1/claim, density_r, seed_fraction]`, `clods`, `hash`, `crumbs`,
      `crumb_dynamics`), `HybridNodeGpu` — 24, `ClodInstanceGpu`/`CrumbGpu` — 80;
      `HybridParamsGpu`/`CrumbGpu` проверяются static assert'ами. Тесты визуального слоя
      находятся в `particle_visuals::tests`, `particle_renderer::tests` (включая
      `gpu_display_modes_render_only_their_selected_layers`,
      `hybrid_gpu_classifies_dense_clods_and_sparse_billboards_from_live_positions`,
      `hybrid_gpu_impact_crumbs_emit_from_velocity_change_and_clear_on_reset`),
      `editor::tests`, `sphere::tests`, `math::tests`; они не заменяют запуск окна, потому
      что naga-валидация и wgpu-пайплайны проверяются только там.

18. **Связный грунт: инварианты модели.** Связи — не визуальный эффект и не трение: это отдельные
    упругие балки, живущие в `bond.rs`/`solver.rs`/`dem.wgsl`; `ParticleGpuRenderer` их не читает.
    - **Обе стороны одинаковы.** В `bond_forces`/`accumulate_bond_forces` всегда читай *общие*
      `bonds[link]` (owner/other, rest_local, rest_length, rest_relative), а не локальные копии;
      сила на `other` = `-direction*N`, на `owner` = противоположная; момент на `other` =
      `-R(q_owner)·(M+T)`, на `owner` — противоположный. Не применяй силу только к одному концу
      (кроме случая, когда второй конец спит: тогда это неподвижная опора, см. ниже).
      `rest_local` и `rest_relative` вычислены в системе владельца; `q_rel=q_owner⁻¹q_other`,
      `q_err=q_rel·q_rest⁻¹`, `θ=quat_log(q_err)`; разложение на кручение вдоль
      `rest_local/rest_length` и изгиб. Ошибка знака/порядка кватернионов не «подкручивает» —
      она раскачивает покоящийся комок.
    - **Порог.** `σ_n=N/A`, `σ_b=|M_b|·r_b/I`, `τ_t=|T_t|·r_b/J`; разрыв при
      `σ_n+σ_b>bond_tensile_strength`, `-σ_n+σ_b>bond_compressive_strength` или
      `τ_t>bond_shear_strength`. Порог один на обе стороны (детерминированные различия
      прочности связей не добавлять без обновления модели и тестов). Битый/неактивный
      `Bond` удаляется навсегда; `flags` зарезервирован под типы связей, не прочность.
    - **Сначала пометь, потом удаляй.** На CPU `bond_broken_pending` разбирается после
      интегрирования позиций; на GPU `bond_forces` ставит бит1 через `atomicOr`, а
      `retire_bonds` снимает бит0 у `flag&3==3`. Не удаляй связь до того, как второй конец
      получит последний сбалансированный импульс (иначе суммарный импульс пары меняется).
    - **Покой и свободный полёт.** Покоящаяся связная сеть не должна самовозбуждаться:
      равномерное поступательное движение и жёсткое вращение не меняют длины/относительные
      ориентации, а ошибки округления не должны расти. Проверка — тест
      `bonded_clod_stays_intact_in_flight...` (сначала `airborne` без пола, 0.25 с) и
      `gpu_bonded_clod_free_flight_matches_the_cpu_reference`. При изменении `bond_modulus`
      помни: FCC-сеть с z≈12 теряет устойчивость при явном шаге 480 Гц около `E>2.2–2.3 МПа`
      (растёт высокочастотная осевая мода; тест с нулевыми скоростями её не ловит — нужен
      тест с ненулевой скоростью/полётом). `DRY_SOIL`/`WET_SAND` держим на 2.0 МПа.
    - **Сон связного грунта.** Пока у зерна есть живая связь, обычное `in_contact`-условие
      для него недостаточно: CPU копит покой при тихой скорости/вращении и проверяет
      `bond_neighbours_quiet`, GPU обновляет таймер в `integrate_positions`, а `bond_sleep`
      засыпает зерно после порога, когда таймеры его и живых соседей достигли порога (спящий
      сосед пропускается). Спящий конец связи — неподвижная опора для бодрствующего (равные
      силы только к бодрствующему концу, как у контактного сна); не убирай это, иначе
      частичный сон теряет связи или взрывается. Не добавляй в `wake_sleepers` правило
      «будить, если любой связанный сосед бодрствует»: это вызывает churn частично спящих
      комков; пробуждение связного кластера на CPU идёт BFS от реально разбуженного зерна,
      на GPU — по мере распространения скорости/контактов. После `retire_bonds` живых связей
      нет — работает обычный сон.
    - **Генерация.** `cohesive_clod` вызывает `cohesive_clod_with_drop_height(..., 2.0)`;
      новый API принимает ещё и неотрицательный конечный зазор `drop_height` (0 допустим),
      не меняя упаковку/связи/поле скоростей кроме общего переноса по Y. `cohesive_clod`
      детерминирован, количество частиц точно `count`, все
      пары не перекрываются (тест 900), сеть связей связна, средняя степень >8, средняя
      длина связи в диапазоне 2r..2.6r, углы/длины хранятся в `Bond`. FCC-решётка не должна
      проявляться в кадре: не уменьшай без причины `LATTICE_JITTER` (0.20) и `MELT_CYCLES`
      (5) и не отключай `relax_overlaps`; связность после обрезки проверяет `lattice_bonds`.
      `CANDIDATE_HEADROOM=1.20` — меняешь пропорции/порции, перепроверь тесты
      `clod_is_deterministic_irregular_and_packed`, `cohesionless_gravel...` (гравий обязан
      иметь ту же форму без связей). `GPU_PARTICLE_COUNT` в `src/particles.rs` = 2048:
      одинаковый радиус 0.065, но 12 288 дают недопустимый разброс обломков; менять только
      вместе с повторной калибровкой материала и бенчмарками.
    - **Совместимость путей.** `Bond` — 48 байт, `MAX_BONDS_PER_PARTICLE=16`,
      `INVALID_BOND=u32::MAX`. `bond_links` должен быть одинаков для CPU и GPU; все
      `bonds`, `bond_active_count`, `broken_bond_count`, `read_bond_flags` (readback) — только
      диагностика. Новые поля в `Particle` не добавляй: рендер и все WGSL читают 64-байтную
      структуру. Для собственной упаковки используй `create_bonds` (cutoff) и сразу проверь
      лимит 16 связей на частицу (паника с понятным сообщением).

19. **Редактор и staged-перезапуск.** `src/editor.rs` — чистый UI-слой: он не создаёт
    GPU-ресурсы, не меняет `ParticleWorld`/`GpuParticleWorld` и не шагает DEM. `EditorState`
    хранит `desired` и `applied` (`SimulationConfig { particle_count, material, drop_height }`)
    и отдельный живой `display_mode`. Кнопки `+/-` меняют `desired`; материал/число/высота
    применяются только в `SimpApp::rebuild_particle_scene` (RESTART, R, F2, F3), которая
    создаёт новый мир через `ParticleDemo::{cpu,gpu}(config)`, сбрасывает `particle_clock` и
    вызывает `renderer.reset_particle_effects()`. Режимы 1 Soil / 2 Spheres / 3 Both
    (кнопки с номерами и клавиши 1/2/3) применяются сразу и не должны сбрасывать мир.
    Старт по умолчанию: GPU, 2048, DRY_SOIL, 2.0 м, 1 Soil. Из кубов (F1) клавиши 1/2/3
    открывают последний использованный backend частиц; F2/F3 пересоздают мир.
    Диапазоны и санитайзер (`sanitize_material`, `material_is_valid`) обязаны не допускать
    панику `SoilMaterial::validate()` из любого достижимого клика: density 400–4000,
    stiffness 1–200 кН/м, 0≤dynamic≤static, restitution/damping/rolling/bond damping в
    [0,1], положительные compressive/shear при положительных modulus+tensile, count
    256–8192, drop_height 0.5–8.0. Не заменяй `ui`-вершины на внешнюю библиотеку и не
    удаляй FPS-вывод: overlay дописывается к FPS-вершинам в тот же buffer. Клавиши 1/2/3
    (режимы), F1/F2/F3 (сцены), R и Esc, окно/DPI/окклюзия и обработка `SurfaceError`
    должны остаться прежними; в rigid
    панель скрыта, а mouse-события не должны менять настройки частиц.

## Рабочий процесс

1. Прочитай README и затрагиваемые модули; изменения делай минимальные и по задаче.
2. Чистую логику (математику, коллизии, решатель, тайминг, сцену, HUD) проверяй
   unit-тестами рядом с кодом в `#[cfg(test)] mod tests`. Новые тестовые фреймворки не нужны.
   CPU-тесты не компилируют WGSL и не создают GPU-устройство. GPU-тесты в `gpu.rs`
   создают headless-адаптер и пропускаются, если его нет; они не заменяют реальный запуск
   окна и проверку кадра. `particle_renderer::tests::visual_soil_surface_*` проверяет
   реальный compute корки на headless GPU и пропускается без адаптера.
3. После правок шейдера, пайплайна, GPU-структур, resize, окна, HUD или тайминга обязательно
   запусти приложение и проверь реальный кадр. `cargo test` сам по себе не ловит ошибки
   валидации wgpu и вёрстки HUD. Для статической кучи полезно снять облако и осевшую кучу.
   Для renderer-изменений дополнительно сними кадр во время удара (пыль и тени) и проверь
   отсутствие `wgpu` validation error в stderr; FPS оценивай по одиночному снимку, а не по
   серии `PrintWindow` подряд. Проверь клавиши 1/2/3 (три режима отображения), F1/F2/F3
   (сцены), широкий и портретный resize и выход по Esc. Для гибрида проверь кадры Soil в
   полёте, при ударе и после оседания, режим Spheres (только сферы, без грунта) и Both
   (оба слоя); для редактора — клики `+/-`, смену пресета/числа/высоты, staged-
   статус, Restart/R, F2/F3 и кнопки режимов с сохранением конфигурации. Для изменений DEM-алгоритма также запусти `clod_bench` (1024 6 dry_soil),
   `gpu_clod_bench` (2048 6 dry_soil), `pile_bench`, `gpu_bench` и release-тесты с
   `-- --ignored`; для правок связей/генерации комка — обычные CPU/GPU-тесты связного
   полёта и удара. Сравнивай `dry_soil`, `wet_sand`, `dry_sand` и `gravel`: сильнее
   связанный материал должен оставлять больше связей и более крупные комки.
4. Если изменились поведение, команды, структура модулей или ограничения — обнови
   `README.md`, а при необходимости и этот файл. Язык README и этого файла — русский;
   имена в коде и комментарии в исходниках — английские, как в существующем стиле.
5. Если изменился ожидаемый кадр, обнови `docs/preview.png`, `docs/falling.png` и
   `docs/dust.png` реальными кадрами клиентской области 1280×720. Не рисуй превью вручную.
6. В отчёте перечисли, что реально запускалось, и отдельно — что не проверялось
   (например, Linux/macOS или визуальный запуск в headless-среде).

## Чек-лист готовности

- [ ] Изменение соответствует запросу; лишних функций и зависимостей нет.
- [ ] `cargo fmt --all -- --check` проходит.
- [ ] `cargo clippy --workspace --all-targets --all-features --locked -- -D warnings` проходит.
- [ ] `cargo test --workspace --all-features --locked` проходит (150 обычных тестов).
- [ ] `cargo test --release -p simp-particles --all-features --locked -- --ignored` проходит
      (2 больших теста частиц).
- [ ] `cargo build --release --locked` проходит.
- [ ] Если затронуты рендер, шейдеры, физика, сцена, HUD, окно или жизненный цикл:
      приложение запущено; проверены заголовок `SIMP Engine v<version>`, фон `#202020`,
      Soil-комок по умолчанию (3D-комки и билборды в полёте, удар/разлёт, осевшая куча),
      FPS в левом верхнем углу, клавиши 1/2/3: только грунт / только сферы / грунт и сферы,
      клики редактора и Restart/R, F1/F2/F3 для смены сцены, resize в широкий и портретный
      режимы и выход по Esc; для частиц также видны материалы, тени, пыль и крошка во время
      удара, а stderr не содержит ошибок валидации. Для Soil отдельно проверь, что в полёте
      нет ожидания корки, а после касания объёмный комок исчезает в том же кадре и его
      зёрна сразу оказываются в сглаженной высотной корке (без расплющивания, смены цвета
      или наложения объёма на грунт); Spheres остаётся отладочным исходным видом и не
      содержит грунтовых комков/билбордов/корки/пыли.
- [ ] README/AGENTS и `docs/preview.png`/`docs/falling.png`/`docs/dust.png` актуальны, если изменилось
      видимое поведение или структура проекта.
