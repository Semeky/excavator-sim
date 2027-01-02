<!-- PROJECT SHIELDS -->
[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![Release][release-shield]][release-url]
[![Downloads][downloads-shield]][downloads-url]

<!-- PROJECT STACK -->
[![Rust][Rust-badge]][Rust-url]
[![wgpu][wgpu-badge]][wgpu-url]
[![winit][winit-badge]][winit-url]
[![WGSL][wgsl-badge]][wgsl-url]



<!-- PROJECT HEADER -->
<br />
<div align="center">
  <h1 align="center">SIMP Engine</h1>

  <p align="center">
    Демо-движок на Rust: кинематический экскаватор, связный DEM-грунт с разрушаемыми связями,
    гибридный GPU-рендер и встроенный редактор материалов на <code>wgpu</code>.
    <br />
    <a href="https://github.com/Semeky/excavator-sim/releases/latest"><strong>Скачать последний релиз »</strong></a>
    <br />
    <br />
    <a href="https://github.com/Semeky/excavator-sim">Исходный код</a>
    &middot;
    <a href="https://github.com/Semeky/excavator-sim/issues/new">Сообщить об ошибке</a>
    &middot;
    <a href="https://github.com/Semeky/excavator-sim/issues/new">Предложить идею</a>
  </p>
</div>



<!-- TABLE OF CONTENTS -->
<details>
  <summary>Содержание</summary>
  <ol>
    <li>
      <a href="#about-the-project">О проекте</a>
    </li>
    <li>
      <a href="#getting-started">Начало работы</a>
      <ul>
        <li><a href="#prerequisites">Требования</a></li>
        <li><a href="#installation">Установка</a></li>
      </ul>
    </li>
    <li>
      <a href="#usage">Использование</a>
      <ul>
        <li><a href="#controls">Управление</a></li>
        <li><a href="#editor">Редактор</a></li>
        <li><a href="#display-modes">Режимы отображения</a></li>
      </ul>
    </li>
    <li><a href="#roadmap">Планы и ограничения</a></li>
    <li><a href="#license">Лицензия</a></li>
  </ol>
</details>



<!-- ABOUT THE PROJECT -->
## About The Project

[![SIMP Engine — сцена экскаватора и встроенный редактор][product-screenshot]](https://github.com/Semeky/excavator-sim/releases/latest)

**SIMP Engine** — исследовательское демо на Rust, которое показывает полный цикл работы с грунтом в одном окне. Кинематический экскаватор черпает связный DEM-грунт, поднимает его, переносит поворотом платформы и высыпает обратно. Физика считается на CPU или GPU с шагом 480 Гц, а рендерер строит объёмные комки, отдельные зёрна, высотную поверхность, пыль, крошку и тени.

Что уже реализовано:

* **Экскаватор из `Excavator.blend`** — 13 групп шарнирных матриц, замкнутый четырёхзвенник ковша, телескопические цилиндры, один draw call по запечённому мешу. Меш встроен в исполняемый файл, поэтому Blender при запуске не нужен.
* **Связный DEM-грунт** — частицы-сферы с трением, сцеплением и rolling resistance; упругие связи-балки работают на растяжение, сжатие, изгиб и кручение и разрушаются при превышении предела. Поддерживаются сон, контактные тела и подшаги 480 Гц; на GPU пробуждение по живым связям распространяется на весь связный кластер до расчёта сил.
* **Гибридный рендер** — плотные группы зёрен становятся объёмными комками, остальные рисуются как 3D-зёрна; севший грунт переходит в визуальную высотную корку. Есть карта теней, GPU-пыль, крошка от ударов и три режима отображения; поле корки и теневой ортобокс следуют за рабочей зоной машины.
* **Встроенный редактор** — четыре пресета, 14 физических свойств, число частиц и высота сброса, а также кнопки режимов отображения. Панель не зависит от внешних UI-библиотек.

Сцена запускается с GPU-грунтом `DrySoil`, 2048 частицами, зазором до пола 0.5 м и режимом `1 SOIL`. Машина стоит на плоском полу; грунт взаимодействует с её кинематическими OBB, но не создаёт обратной динамической реакции на экскаватор.



<!-- GETTING STARTED -->
## Getting Started

### Prerequisites

* **Rust 1.84+** и Cargo — установите через [rustup](https://rustup.rs/).
* **GPU с поддержкой compute-шейдеров**: Vulkan, DirectX 12, Metal или OpenGL ES. Основной и проверенный путь — Windows 11 + Vulkan.
* **Blender** нужен только для повторного экспорта модели в `assets/excavator.mesh`. Для запуска и сборки приложения он не требуется.

### Installation

1. Клонируйте репозиторий:
   ```sh
   git clone https://github.com/Semeky/excavator-sim.git
   cd excavator-sim
   ```
2. Соберите и запустите приложение (из корня репозитория):
   ```powershell
   cargo run --release --locked
   ```
   Для сборки без запуска:
   ```powershell
   cargo build --release --locked
   ```
3. Готовый исполняемый файл появится в `target\release\simp-engine.exe`. На Windows также можно скачать собранный архив со страницы [Releases](https://github.com/Semeky/excavator-sim/releases).

> **Примечание.** В репозитории нет готовых бинарников для Linux и macOS. Команды Cargo кроссплатформенные, но эти платформы пока не проверялись.

### Проверка

Из корня репозитория:

```powershell
# Зачётный GPU-прогон: отсутствие адаптера или устройства — ошибка.
$env:SIMP_REQUIRE_GPU = "1"
cargo test --workspace --all-features --locked

# Обычный headless-прогон: GPU-тесты без адаптера явно пропускаются с причиной.
Remove-Item Env:SIMP_REQUIRE_GPU -ErrorAction SilentlyContinue
cargo test --workspace --all-features --locked
```

Пропуск GPU-теста не подтверждает GPU-проверку. Для зачётного прогона оставляйте `SIMP_REQUIRE_GPU=1`: в этом режиме пропуск превращается в ошибку.

#### Отдельный тестовый бенчмарк

`profile_gpu_deposition_8192` — offscreen-сценарий 1280×720 с 8192 зёрнами и непрерывной подачей в тестовом DEM-мире. Это не поведение интерактивного окна: в окне весь выбранный грунт создаётся одним связным комком. Запуск:

```powershell
cargo test --release --locked profile_gpu_deposition_8192 -- --ignored --nocapture
```

Контрольный запуск 2027-01-02, Windows, AMD Radeon R9 M380 (Vulkan), release-сборка: во время подачи median 15.420 мс / p95 21.016 мс, после оседания median 10.196 мс / p95 11.551 мс; смещение осевшего грунта за 10 с — p95 0 м, max 0 м. Это лабораторный сценарий, а не обещание производительности на другой GPU.



<!-- USAGE EXAMPLES -->
## Usage

Запуск открывает окно 1280×720 с заголовком `SIMP Engine v0.1.0`. Единственная интерактивная сцена — экскаватор с GPU-грунтом; отдельного переключателя старых сцен нет. Панель редактора видна слева, подсказки и телеметрия — внизу окна.

### Controls

| Ввод | Действие |
| --- | --- |
| **W / S** | Ехать вперёд / назад |
| **A / D** | Поворачивать гусеничную базу |
| **Space** | Тормоз |
| **Q / E** | Поворачивать платформу |
| **I / K** | Поднимать / опускать стрелу |
| **J / L** | Двигать рукоять |
| **U / O** | Раскрывать / загребать ковш (`U` — открыть, `O` — зачерпнуть) |
| **C** | Переключить внешнюю камеру и вид из кабины |
| **ПКМ + перетаскивание** | Вращать активную камеру |
| **Стрелки** | Внешняя камера и дистанция |
| **1 / 2 / 3** | Только грунт / только физические сферы / оба слоя |
| **R** | Пересоздать машину и грунт с применением настроек редактора |
| **F4** | Войти в сцену экскаватора или пересоздать её |
| **Esc** | Выход |

Клавиши **1/2/3** меняют только представление и не сбрасывают мир. **F1/F2/F3** и **4** не назначены. При потере фокуса удерживаемые клавиши очищаются.

Как загрузить ковш: раскройте его клавишей **U**, вынесите рукоять **J** и опустите стрелу **K** к куче. **O + L** загребают с подтягиванием рукояти, **I** или **O + I** поднимают ковш с грунтом. **Q/E** переносят груз поворотом платформы, а **U** с наклоном рукояти помогает его высыпать. Грунт удерживается контактами со стенками и дном ковша, трением и тяжестью; частицы не приклеиваются к ковшу, поэтому перевёрнутый или переполненный ковш может просыпать часть груза.



### Editor

Панель **SOIL + SIMULATION EDITOR** — часть окна. Она меняет физический материал, число частиц и высоту сброса, но не запускает физику сама по себе:

* **Пресеты материала:** `DRY SOIL`, `DRY SAND`, `WET SAND`, `GRAVEL`. Пресет сразу меняет внешний вид грунта, но физические параметры применяются только при перезапуске.
* **14 свойств:** плотность, статическое и динамическое трение, восстановление при ударе, сцепление, жёсткость контакта, демпфирование контакта, сопротивление качению, линейное сопротивление, модуль связей, прочности связей на растяжение/сжатие/сдвиг и демпфирование связей. Кнопки `+/-` меняют значение; **Shift** включает крупный шаг.
* **Симуляция:** `PARTICLES` — от 256 до 8192 с шагом 256; `DROP HEIGHT` — зазор от низа комка до пола от 0.50 до 8.00 м с шагом 0.25 м.
* **`RESTART [R]`** пересоздаёт машину и грунт, сбрасывает позу, камеру, часы и визуальные эффекты. Текущий режим отображения сохраняется.
* **Staged-изменения:** материал, число частиц и высота применяются только через `R`/`RESTART` (или `F4`). Кнопки и клавиши режимов отображения пересоздают мир не сразу.

Колесо мыши прокручивает панель, если окно невысокое. Вся выбранная масса грунта создаётся сразу одним связным комком и падает под DEM; непрерывной подачи грунта в интерактивной сцене нет.



### Display Modes

| Клавиша | Режим | Что рисуется |
| :-: | --- | --- |
| **1** | `SOIL` | Только грунтовые слои: объёмные комки, 3D-зёрна, визуальная корка, пыль и крошка. Физические сферы скрыты. |
| **2** | `SPHERES` | Только исходные PBR-сферы и камни. Без комков, 3D-зёрен, корки, пыли и крошки. |
| **3** | `BOTH` | Грунтовые слои и физические сферы вместе. |

Режимы переключаются кнопками панели или клавишами **1/2/3** мгновенно и не требуют перезапуска. Это только визуальные слои: физика, контакты и связи не меняются.



<!-- ROADMAP -->
## Roadmap

- [x] Кинематический экскаватор с замкнутым четырёхзвенником ковша и контактом OBB с грунтом
- [x] CPU/GPU DEM со связями, разрушением, сном и подшагами 480 Гц
- [x] Гибридный рендер: комки, 3D-зёрна, корка, тени, пыль и крошка
- [x] Встроенный редактор материалов, числа частиц и высоты сброса
- [ ] Автоматическая сборка релизов и CI для `fmt`, Clippy и тестов
- [ ] Проверка и поддержка Linux и macOS
- [ ] Калибровка материалов и расширение редактора

### Known Limitations

* **Машина кинематическая.** Нет подвески, опрокидывания, физической гидравлики и обратного динамического воздействия грунта на экскаватор; DEM-частицы не меняют его движение.
* **Контакт — сферический прокси.** Визуальные клампы состоят из 2–4 сфер, но DEM считает одну сферу радиуса `r`. Связь соединяет центры этих сфер.
* **Связь — упругая балка с мгновенным хрупким разрушением.** Нет накопления повреждений, пластичности, усталости и пост-пикового разупрочнения. Параметры демонстрационные и не откалиброваны по конкретному грунту.
* **Корка и гибридные комки — только рендер.** Корка не участвует в контактах, связях и сне, а комки не являются физическими телами; при этом комки и частицы отбрасывают тени через отдельные shadow-пайплайны.
* **CPU и GPU не совпадают бит-в-бит** из-за разного порядка суммирования, схемы трения и атомарных списков сетки. Тесты проверяют инварианты, а не совпадение кадров.
* **Проверенная платформа — Windows 11 + Vulkan.** Linux/macOS не тестировались, CI не настроен.
* **Лицензия не указана.** Файл `LICENSE` в репозитории отсутствует (подробнее в разделе [Лицензия](#license)).

Идеи и известные проблемы: [Issues](https://github.com/Semeky/excavator-sim/issues).



<!-- LICENSE -->
## License

Открытая лицензия пока не добавлена: файл `LICENSE` отсутствует. До добавления лицензии у проекта нет условий открытой лицензии для повторного использования, распространения или изменения кода. Если вы хотите использовать SIMP Engine вне личного ознакомления, свяжитесь с автором.



<!-- MARKDOWN LINKS & IMAGES -->
[contributors-shield]: https://img.shields.io/github/contributors/Semeky/excavator-sim.svg?style=for-the-badge
[contributors-url]: https://github.com/Semeky/excavator-sim/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/Semeky/excavator-sim.svg?style=for-the-badge
[forks-url]: https://github.com/Semeky/excavator-sim/network/members
[stars-shield]: https://img.shields.io/github/stars/Semeky/excavator-sim.svg?style=for-the-badge
[stars-url]: https://github.com/Semeky/excavator-sim/stargazers
[issues-shield]: https://img.shields.io/github/issues/Semeky/excavator-sim.svg?style=for-the-badge
[issues-url]: https://github.com/Semeky/excavator-sim/issues
[release-shield]: https://img.shields.io/github/v/release/Semeky/excavator-sim?style=for-the-badge&label=release
[release-url]: https://github.com/Semeky/excavator-sim/releases/latest
[downloads-shield]: https://img.shields.io/github/downloads/Semeky/excavator-sim/total.svg?style=for-the-badge
[downloads-url]: https://github.com/Semeky/excavator-sim/releases
[product-screenshot]: docs/preview.png
[Rust-badge]: https://img.shields.io/badge/Rust-1.84%2B-000000?style=for-the-badge&logo=rust&logoColor=white
[Rust-url]: https://www.rust-lang.org/
[wgpu-badge]: https://img.shields.io/badge/wgpu-25.0.2-3b82f6?style=for-the-badge&logo=rust&logoColor=white
[wgpu-url]: https://wgpu.rs/
[winit-badge]: https://img.shields.io/badge/winit-0.30-4f46e5?style=for-the-badge&logo=rust&logoColor=white
[winit-url]: https://github.com/rust-windowing/winit
[wgsl-badge]: https://img.shields.io/badge/WGSL-shaders-111827?style=for-the-badge&logo=wgpu&logoColor=white
[wgsl-url]: https://www.w3.org/TR/WGSL/
