<!-- Improved compatibility of back to top link: see https://github.com/othneildrew/Best-README-Template/pull/73 -->
<a id="readme-top"></a>
<!--
*** README подготовлен по шаблону Best-README-Template:
*** https://github.com/othneildrew/Best-README-Template
*** Спасибо othneildrew за шаблон.
-->



<!-- PROJECT SHIELDS -->
[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![Release][release-shield]][release-url]
[![Downloads][downloads-shield]][downloads-url]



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
      <ul>
        <li><a href="#built-with">Технологии</a></li>
        <li><a href="#gallery">Галерея</a></li>
      </ul>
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
    <li><a href="#contributing">Участие в разработке</a></li>
    <li><a href="#license">Лицензия</a></li>
    <li><a href="#contact">Контакты</a></li>
    <li><a href="#acknowledgments">Благодарности</a></li>
  </ol>
</details>



<!-- ABOUT THE PROJECT -->
## About The Project

[![SIMP Engine — сцена экскаватора и встроенный редактор][product-screenshot]](https://github.com/Semeky/excavator-sim/releases/latest)

**SIMP Engine** — исследовательское демо на Rust, которое показывает полный цикл работы с грунтом в одном окне. Кинематический экскаватор черпает связный DEM-грунт, поднимает его, переносит поворотом платформы и высыпает обратно. Физика считается на CPU или GPU с шагом 480 Гц, а рендерер строит объёмные комки, отдельные зёрна, высотную поверхность, пыль, крошку и тени.

Что уже реализовано:

* **Экскаватор из `Excavator.blend`** — 13 групп шарнирных матриц, замкнутый четырёхзвенник ковша, телескопические цилиндры, один draw call по запечённому мешу. Меш встроен в исполняемый файл, поэтому Blender при запуске не нужен.
* **Связный DEM-грунт** — частицы-сферы с трением, сцеплением и rolling resistance; упругие связи-балки работают на растяжение, сжатие, изгиб и кручение и разрушаются при превышении предела. Поддерживаются сон, контактные тела и подшаги 480 Гц.
* **Гибридный рендер** — плотные группы зёрен становятся объёмными комками, остальные рисуются как 3D-зёрна; севший грунт переходит в визуальную высотную корку. Есть карта теней, GPU-пыль, крошка от ударов и три режима отображения.
* **Встроенный редактор** — четыре пресета, 14 физических свойств, число частиц и высота сброса, а также кнопки режимов отображения. Панель не зависит от внешних UI-библиотек.

Сцена запускается с GPU-грунтом `DrySoil`, 2048 частицами, зазором до пола 0.5 м и режимом `1 SOIL`. Машина стоит на плоском полу; грунт взаимодействует с её кинематическими OBB, но не создаёт обратной динамической реакции на экскаватор.

<p align="right">(<a href="#readme-top">back to top</a>)</p>



### Built With

* [![Rust][Rust-badge]][Rust-url]
* [![wgpu][wgpu-badge]][wgpu-url]
* [![winit][winit-badge]][winit-url]
* [![WGSL][wgsl-badge]][wgsl-url]

<p align="right">(<a href="#readme-top">back to top</a>)</p>



### Gallery

| Экскаватор | Связный комок в полёте | Удар, пыль и разлёт комков |
| :-: | :-: | :-: |
| ![Сцена экскаватора](docs/excavator.png) | ![Комок грунта в полёте](docs/falling.png) | ![Удар комка о площадку](docs/dust.png) |

<p align="right">(<a href="#readme-top">back to top</a>)</p>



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

<p align="right">(<a href="#readme-top">back to top</a>)</p>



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

<p align="right">(<a href="#readme-top">back to top</a>)</p>



### Editor

Панель **SOIL + SIMULATION EDITOR** — часть окна. Она меняет физический материал, число частиц и высоту сброса, но не запускает физику сама по себе:

* **Пресеты материала:** `DRY SOIL`, `DRY SAND`, `WET SAND`, `GRAVEL`. Пресет сразу меняет внешний вид грунта, но физические параметры применяются только при перезапуске.
* **14 свойств:** плотность, статическое и динамическое трение, восстановление при ударе, сцепление, жёсткость контакта, демпфирование контакта, сопротивление качению, линейное сопротивление, модуль связей, прочности связей на растяжение/сжатие/сдвиг и демпфирование связей. Кнопки `+/-` меняют значение; **Shift** включает крупный шаг.
* **Симуляция:** `PARTICLES` — от 256 до 8192 с шагом 256; `DROP HEIGHT` — зазор от низа комка до пола от 0.50 до 8.00 м с шагом 0.25 м.
* **`RESTART [R]`** пересоздаёт машину и грунт, сбрасывает позу, камеру, часы и визуальные эффекты. Текущий режим отображения сохраняется.
* **Staged-изменения:** материал, число частиц и высота применяются только через `R`/`RESTART` (или `F4`). Кнопки и клавиши режимов отображения пересоздают мир не сразу.

Колесо мыши прокручивает панель, если окно невысокое. Вся выбранная масса грунта создаётся сразу одним связным комком и падает под DEM; непрерывной подачи грунта в интерактивной сцене нет.

<p align="right">(<a href="#readme-top">back to top</a>)</p>



### Display Modes

| Клавиша | Режим | Что рисуется |
| :-: | --- | --- |
| **1** | `SOIL` | Только грунтовые слои: объёмные комки, 3D-зёрна, визуальная корка, пыль и крошка. Физические сферы скрыты. |
| **2** | `SPHERES` | Только исходные PBR-сферы и камни. Без комков, 3D-зёрен, корки, пыли и крошки. |
| **3** | `BOTH` | Грунтовые слои и физические сферы вместе. |

Режимы переключаются кнопками панели или клавишами **1/2/3** мгновенно и не требуют перезапуска. Это только визуальные слои: физика, контакты и связи не меняются.

<p align="right">(<a href="#readme-top">back to top</a>)</p>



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
* **Корка и гибридные комки — только рендер.** Они не участвуют в контактах, связях, сне и расчёте теней от частиц.
* **CPU и GPU не совпадают бит-в-бит** из-за разного порядка суммирования, схемы трения и атомарных списков сетки. Тесты проверяют инварианты, а не совпадение кадров.
* **Проверенная платформа — Windows 11 + Vulkan.** Linux/macOS не тестировались, CI не настроен.
* **Лицензия не указана.** Файл `LICENSE` в репозитории отсутствует (подробнее в разделе [Лицензия](#license)).

Идеи и известные проблемы: [Issues](https://github.com/Semeky/excavator-sim/issues).

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- CONTRIBUTING -->
## Contributing

Вклад приветствуется. Если у вас есть идея или найден баг, создайте [issue](https://github.com/Semeky/excavator-sim/issues). Для изменений кода удобен обычный поток через fork и pull request:

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

Перед отправкой PR выполните проверки из корня репозитория:

```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --all-features --locked
cargo build --release --locked
```

GPU-тесты требуют доступного адаптера и пропускаются с сообщением, если его нет. После правок шейдеров, пайплайнов, GPU-структур, окна, HUD или таймингов запустите приложение и проверьте реальный кадр. Инженерные инварианты и детали архитектуры — в [AGENTS.md](AGENTS.md).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Top contributors:

<a href="https://github.com/Semeky/excavator-sim/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=Semeky/excavator-sim" alt="contrib.rocks image" />
</a>



<!-- LICENSE -->
## License

Открытая лицензия пока не добавлена: файл `LICENSE` отсутствует. До добавления лицензии у проекта нет условий открытой лицензии для повторного использования, распространения или изменения кода. Если вы хотите использовать SIMP Engine вне личного ознакомления, свяжитесь с автором.

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- CONTACT -->
## Contact

Автор — **Semeky** — [@Semeky](https://github.com/Semeky)

Project Link: [https://github.com/Semeky/excavator-sim](https://github.com/Semeky/excavator-sim)

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- ACKNOWLEDGMENTS -->
## Acknowledgments

* [Best-README-Template](https://github.com/othneildrew/Best-README-Template) — структура этого README
* [Rust](https://www.rust-lang.org/) — язык проекта
* [wgpu](https://wgpu.rs/) — графический API и WGSL-шейдеры
* [winit](https://github.com/rust-windowing/winit) — окно и ввод
* [bytemuck](https://github.com/Lokathor/bytemuck) и [pollster](https://github.com/zesterer/pollster) — сериализация GPU-структур и блокирующее ожидание
* [Blender](https://www.blender.org/) — исходная модель экскаватора и экспорт меша

<p align="right">(<a href="#readme-top">back to top</a>)</p>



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
