# Compact runs: what they cost and what they lose

`tropoi compact RUN.trop` writes a run as a few functions of time, each times one set of
spectral coefficients ([format](../../ARCHITECTURE.md#compact-files)). The viewer holds
those and sums them for the times a plot asks for. It never holds the saved states.

These are measurements, not acceptance criteria. Nobody has set a limit for the error of a compact file.

## The run

`toy-mars.trop`: two Mars years of a gray T21L25 Mars with MOLA terrain and orographic drag, 8025 states at six to a sol
([#197](https://github.com/AlexandreEros/Palintropos/pull/197); 1,263,716,671 bytes, SHA-256 `2ede53cc…5840`, code `448a8d6f`). Its full
command is in the file and in every compact file made from it.
Measured on 1 January 2027 on an MX110 (2 GB) under WSL 2. The file has 246 functions: 42 of the clocks
(three harmonics of the solar day times three of the orbit), 2 of trend, 200 modes of weather, and the
first and last states exactly.

| | Run | Compact, 200 modes | Ratio |
| --- | ---: | ---: | ---: |
| File | 1205 MiB | 20.0 MiB | 60 |
| State on the GPU | 1177 MiB | 36.1 MiB | 33 |
| GPU memory once open, by the driver (16 MiB of it the CUDA context) | 1312 MiB | 52 MiB | 25 |
| GPU memory after the plots measured, working memory included | 1667 MiB | 531 MiB | 3 |
| Memory of the process, largest | 2005 MiB | 913 MiB | 2 |
| Time to open | 10 to 15 s, or 42 s with nothing in the disk cache | 0.5 s | |
| Map of T, the next state | 2 ms | 1 to 3 ms | |
| Section of v′T′, mean of 2400 states | 5.5 s | 0.8 s | |
| Section of T, mean of every state | 32 ms | 32 ms | |
| Spectrum in time of T by latitude, then of another quantity | 2.6 s, 0.7 s | 2.0 s, 0.4 s | |

The working memory is that of the largest plots, here spectra in time of 8025 states; what is not in use goes back to the card when
the next plot begins. Half of the file is the radiative fluxes, kept as their 50 samples in 16 bits. A thousandfold reduction was not reached. The
clocks alone would be 170 times smaller than the states on the GPU and hold 81 % of the variance of the wind.

## Error against the number of modes

Of the variance in time over the sphere and the column, and rms. The run's own rms change is 22 m/s, 17 K and 3.4 %.

| Modes | State on the GPU | File | Wind | T | ln pₛ | Eddy kinetic energy, regression on the run |
| ---: | ---: | ---: | --- | --- | --- | ---: |
| 0 | 7 MiB | 11.3 MiB | 81.1 %, 9.4 m/s | 95.7 %, 3.6 K | 80.5 %, 1.5 % | 0.59 |
| 50 | 14 MiB | 13.5 MiB | 92.2 %, 6.0 m/s | 98.4 %, 2.2 K | 98.3 %, 0.44 % | 0.78 |
| 200 | 36 MiB | 20.0 MiB | 95.2 %, 4.7 m/s | 99.1 %, 1.7 K | 99.5 %, 0.23 % | 0.84 |
| 600 | 95 MiB | 38.4 MiB | 97.1 %, 3.7 m/s | 99.4 %, 1.3 K | 99.8 %, 0.14 % | 0.89 |

What follows from the plots compared ([raw](raw/mars-200-modes.txt)), at 200 modes:

- **Means over time are close.** The zonal-mean sections of T and u over the two years differ by 0.006 K and 0.009 m/s rms.
- **Eddy energy is too low.** The weather that is left out is missing from it: 16 % over 400 sols. The fluxes v′T′ and u′v′
  lose 0.5 % and 2 %, with rms differences of 8 % and 17 % of their spread.
- **Small scales lose most.** A map of ζ has an rms error of 30 % of its spread and one of w, 49 %.
- **More modes help slowly.** From 200 to 600 the wind's error falls by a fifth.

## Other runs

| Run | States | Functions | File | Wind | T |
| --- | ---: | ---: | --- | --- | --- |
| Ben 1, orbits 121–180 | 1465 | 205 | 355 to 15.0 MiB | 90.9 %, 2.8 m/s | 96.3 %, 0.77 K |
| Williamson 5, 60 modes | 361 | 65 | 21.8 to 0.3 MiB | 99.8 %, 0.15 m/s | |
| Held–Suarez T42L20 | 121 | 121 | 62.4 to 33.6 MiB | 100 % | 100 % |

Held–Suarez was saved every ten days, so each state is new weather: it needs as many functions as states, and there is
nothing to gain. Ben 1 has no clock: its star does not move in its sky.

Making the Mars files took 70 to 110 s and up to 2.3 GiB of memory, part of it pages of a temporary file (the output of each
command is in [`raw/`](raw/)).

## What this says about the architecture

- **The state no longer decides the memory.** With 200 modes it takes 36 MiB, less than the radiative fluxes (41 MiB as float32
  for 50 samples) and than the working memory of a plot. The next savings are there, and not in a stronger reduction of the state.
- **Time belongs in the coefficients, not in the plots.** One place in the engine forms the coefficients of a sample, so maps, sections,
  spectra and streamfunctions needed no version of their own. Means of products and transforms in time became faster, because they
  work on 246 functions in place of thousands of states.
- **The clocks hold the climate and not the weather.** 42 functions hold 96 % of the variance of T and 81 % of that of the wind; 200
  modes of weather bring the wind to 95 %, and 600 to 97 %. A compact file is for the climate, its cycles and the large eddies. The
  run is for single storms, small scales and energy budgets.
- **Gains depend on how often states are saved**, compared with how long the weather remembers: 33 times on Mars at six
  states a sol, 7 on Ben 1, none on Held–Suarez every ten days.

Not tried: fields in 8 bits on the GPU (on disk they are integers already, and a study of this run found that 8 bits with a step for each mode,
row and degree add almost nothing to the error), sparse coefficients, modes of each degree or level apart, sampling that
adapts to the weather, and storing what is left out. Without the last, a compact file cannot give back its run's states.

## Checks

`tools/spectral_gpu_viewer/run.sh compact` sums the states of a compact file in double precision, holds them as any run's are, and
compares every kind of plot, among them bands of frequency, signals, coherence, times between two states and phases of the clocks. 1489 plots of [Mars](raw/check-mars-200-modes.txt), and of
[Ben 2 and Williamson 5](raw/check-ben2-3d-and-w5.txt), differ by at most 7 × 10⁻⁴ of their largest value (coherence and weak oscillations of
surface pressure) and mostly by 10⁻⁶. So what the viewer shows is what the file holds, and the errors above are the file's.

## Reproducing

```
tropoi compact toy-mars.trop --out mars-200.trop             # about 50 s; also --modes 0, 50, 600
python tools/spectral_gpu_viewer/bench_compact.py measure mars-200.trop compact.npz
python tools/spectral_gpu_viewer/bench_compact.py measure toy-mars.trop run.npz
python tools/spectral_gpu_viewer/bench_compact.py compare compact.npz run.npz
```
