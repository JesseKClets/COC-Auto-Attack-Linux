# COC Auto Attack for Linux

A Clash of Clans farming bot for Linux. It controls the game through ADB, so it doesn't use your mouse and you can keep working while it runs. Built for and tested on [Waydroid](https://waydro.id/).

This is a fork of [Ishanoshada/COC-Auto-Attack](https://github.com/Ishanoshada/COC-Auto-Attack), the original bot for Windows. The Windows version is still included: see the [Windows guide](docs/WINDOWS.md).

> [!WARNING]
> Bots are against Supercell's Terms of Service and can get your account **permanently banned**. Don't use this on an account you can't afford to lose.

| Attacking | Upgrading walls |
|---|---|
| ![Troops, heroes and spells deployed around a base](docs/linux-attack.jpg) | ![Walls selected in the upgrade menu](docs/linux-walls.jpg) |

## What it does

- **Finds good bases:** skips bases with less than 500,000 gold + elixir.
- **Deploys quickly:** troops around the base, up to three heroes with their abilities, and spells, in about 6 seconds. Placement, order and timing vary.
- **Ends early:** leaves at 50-53% damage, or 40-45 seconds after deploying.
- **Collects rewards:** opens the chests and bonuses that pop up, then starts the next attack.
- **Upgrades walls:** when gold or elixir is full and a builder is free. It never uses gems or Wall Rings.

A win takes about 40 seconds with the account it was tested on.

## What you need

- Linux with Waydroid. Another Android emulator or a phone with USB debugging may work, but is untested.
- An Android screen of **1920 x 1080, landscape**. Everything is placed by pixel position.
- `adb` and `scrcpy`. scrcpy is needed for zooming and deploying.
- Python 3.9 or newer. Menu option 2 needs Python 3.12 or older.
- **This army layout**, from left to right in the battle bar:
  1. one troop card
  2. your heroes, up to three
  3. one spell card, up to 11 spells

It was tested with a mixed Barbarian/Archer card, three heroes and 11 Earthquakes. For another layout, change the card positions at the top of `adb_farm.py`.

## Setup

Install the tools and the bot (Arch / CachyOS, with [uv](https://docs.astral.sh/uv/)):

```bash
sudo pacman -S android-tools scrcpy uv
git clone https://github.com/JesseKClets/COC-Auto-Attack-Linux.git
cd COC-Auto-Attack-Linux
uv venv --python 3.12
uv pip install -r requirements.txt
```

Set the Waydroid screen size, then restart Waydroid:

```bash
waydroid prop set persist.waydroid.width 1920
waydroid prop set persist.waydroid.height 1080
waydroid session stop
waydroid show-full-ui
```

Open Clash of Clans and go to your village. If Android asks to allow USB debugging, allow it.

## Usage

```bash
.venv/bin/python main.py --attacks 5
```

| Menu | What it does |
|---|---|
| **1** | Attacks by itself. This is the one you normally want. |
| **2** | Same, but also logs the loot of every attack to `loot_log.csv` and stops at 24 million gold or elixir. |
| **3** | Finds a base, then lets you deploy yourself. |
| **4** | Only looks at the screen and prints what it recognises. Try this first. |

Press **Ctrl+C** to stop. If you stop during a battle, finish it yourself.

| Option | Default | What it does |
|---|---|---|
| `--attacks N` | 10 | Stop after N attacks, 0 = no limit |
| `--min-loot N` | 500000 | Skip bases with less gold + elixir, 0 = attack every base |
| `--end-damage N` | 50 | End the battle at N to N+3 percent |
| `--wall-reserve N` | 5000000 | Gold and elixir to keep when upgrading walls |
| `--no-walls` | off | Don't upgrade walls |
| `--serial ID` | automatic | Pick a device from `adb devices` |

If gold and elixir both stay full, for example because no builder is free, the bot stops.

## Problems

- **"Android can't take screenshots any more":** restart Waydroid.
- **It gets stuck on a screen:** it stops by itself and saves what it saw as `stuck_screen.png`. Check that image for your name before sharing it.
- **A game update changed the buttons:** the images in `adb_assets/` need to be cropped again.
- **Below 50% when time runs out:** the bot has to surrender. That confirmation box hasn't been tested yet, so you may have to finish that battle yourself.

## Files

| File | Purpose |
|---|---|
| `main.py` | Menu and options, and the Windows bot |
| `adb_farm.py` | The attack on Linux |
| `adb_walls.py` | Wall upgrades |
| `adb_backend.py` | Screenshots and touches over ADB |
| `loot_reader.py` | Reads loot, damage and storages |
| `tests/` | Run with `python3 -m unittest discover -s tests` |

## Credits

The original bot is by [Ishanoshada](https://github.com/Ishanoshada/COC-Auto-Attack). If you want to donate, the links to the original author are in the [Windows guide](docs/WINDOWS.md). The Linux version was made with the help of Claude Code.

For educational purposes only. Not affiliated with Supercell.
