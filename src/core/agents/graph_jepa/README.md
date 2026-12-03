# Action-Conditioned Graph-JEPA dla Smart Grid

Krótkie wprowadzenie do podejścia rozwijanego na branchu `feature/graph-jepa` — łączącego **dynamiczną reprezentację grafową sieci elektroenergetycznej**, **model świata Graph-JEPA z regularyzacją `SIGReg`**, **kontrfaktyczny trening przyczynowy (Online DAgger)** oraz **Runtime Safety Shield**.

---

## 1. Dlaczego szukamy alternatywy dla bazowego `RL2Grid`?

Domyślne algorytmy w `third_party/RL2Grid` (`PPO`, `SAC`, `DQN`) spłaszczają całą sieć do jednego wektora liczb w MLP (`185` cech dla `bus14`) i uczą się czysto metodą prób i błędów (*model-free*):
- **nie widzą topologii sieci** ani fizycznego podziału szyn w podstacjach,
- **nie przenoszą się** między sieciami różnych rozmiarów (`bus14` → `bus36` → `bus118`),
- wymagają **dziesiątek milionów kroków** symulatora (po `1.57M` kroków płaski `PPO` osiąga u nas `49.4%` przeżywalności i kończy tylko `2/15` pełnych miesięcy),
- nie generują prognozy fizycznej ani wyjaśnienia decyzji dla operatora sieci.

---

## 2. Cztery filary naszego podejścia

### ① Dynamiczny Graf Szyn (*Busbar Graph*)
W Grid2Op główną akcją topologiczną jest **podział szyn (*bus splitting*)** — jedna podstacja rozszczepia się fizycznie na dwa niezależne węzły elektryczne (Szynę 1 i Szynę 2), co przekierowuje rozpływ mocy i gasi przeciążenia.
- Zamiast 1 węzła na podstację tworzymy **2 węzły na podstację** (`N = 2 * n_sub`: `28` dla `bus14`, `72` dla `bus36`, `236` dla `bus118`).
- W każdym kroku krawędzie (linie przesyłowe) **dynamicznie przepinają się** między Szyną 1 i Szyną 2 zgodnie z `obs.topo_vect`.
- Akcje kodujemy jako lokalny wektor wpływu na dotknięte stacje (`[N, 4]`), a **te same wagi** Graph Transformera działają na sieciach dowolnego rozmiaru.

### ② Model świata Graph-JEPA + `SIGReg` (bez rekonstrukcji szumu i bez EMA)
Klasyczne modele świata rekonstruujące surowe obserwacje marnują pojemność na losowy szum OZE (wiatr/słońce). **JEPA (*Joint-Embedding Predictive Architecture*)** przewiduje wyłącznie **przyszły wektor ukryty (latent)** $z_{t+k} \in \mathbb{R}^{64}$:
- **Enkoder (`Edge-Biased Graph Transformer`, `1.47M` parametrów):** zamienia graf sieci na latenty węzłów $H_t$ oraz globalny latent $z_t$ (udostępnia też mapy uwagi pod przyszłą wyjaśnialność).
- **Predyktor (`AdaLN-Zero`):** akcja moduluje warstwy Transformera; inicjalizacja zerami stabilizuje wielokrokowe predykcje. Z przewidywanego latentu głowice pomocnicze odczytują przyszłe $\max\rho$, odsetek przeciążonych linii, prawdopodobieństwo blackoutu i nagrodę.
- **`SIGReg` (*LeJEPA / LeWorldModel, 2026*):** zapobiega kolapsowi JEPA (przewidywaniu samych duplikatów) bez kruchych sieci EMA. Rzutuje batch latentów na `256` losowych kierunków 1D i testem Eppsa–Pulleya dopasowuje chmurę punktów do izotropowego Gaussa $\mathcal{N}(0, \mathbf{I})$.

### ③ Kontrfaktyczny trening przyczynowy + Online DAgger
Sam offline model świata utknął na **`15.2%`** (klasyczny *action confounding*: w losowych danych większość losowych przełączeń szkodzi, więc model niemal zawsze wybierał `do_nothing`).
- **Counterfactual Branching:** w przeciążonych stanach ($\max\rho \ge 0.85$) sprawdzamy w treningu przez `obs.simulate()` skutek wszystkich akcji z **tego samego stanu `s`**, ucząc model czystego efektu przyczynowego każdego podziału szyn (oraz destylując ranking do szybkiej głowicy `policy_head`).
- **Online DAgger (2 rundy):** puszczamy aktualnego agenta na scenariuszach treningowych, zbieramy trudne stany, w których się mylił, i douczamy model (błąd on-policy spadł z `35.6%` do `25.3%`).

### ④ Sterowanie: System 1 + System 2 + opcjonalny Safety Shield
```mermaid
flowchart LR
    G["Grid2Op obs -> Busbar Graph G_t"] --> C{"max_rho >= 0.85?"}
    C -- "Nie (System 1)" --> Idle["Do Nothing (~0 ms)"]
    C -- "Tak (System 2)" --> WM["Graph-JEPA: ranking akcji (~11-16 ms)"]
    WM -- "Tryb 0-sim" --> A1["Top-1 akcja"]
    WM -- "Tryb + Shield" --> Sh["obs.simulate() tylko dla Top-5 (~15 ms)"]
    Sh --> A2["Najbezpieczniejsza zweryfikowana akcja"]
```

---

## 3. Wyniki na `bus14` (`difficulty=0`, 50 akcji)

Czysty podział bez przecieku: trening na `chronics 30..1003`, walidacja na `15..29`, benchmark na **15 całkowicie niewidzianych 28-dniowych scenariuszach `0..14` (`8064` kroków każdy)** na pojedynczym **RTX 4070 (`bf16`, `4.5 GB` VRAM)**:

| Agent | Przeżywalność (śr.) | Mediana | Pełne miesiące (`100%`) | `Overload Rew` | Czas `Sys2` | `simulate()` / `Sys2` |
|---|---:|---:|---:|---:|---:|---:|
| `DoNothing` | `15.23%` | `13.5%` | `0.0%` (0/15) | `-5.0` | `0.0 ms` | `0` |
| `RL2Grid-PPO` *(MLP, `1.57M` kroków)* | `49.37%` | `56.4%` | `13.3%` (2/15) | `-5.0` | `1.3 ms` | `0` |
| `GraphJEPA-MPC` *(tylko offline WM)* | `15.23%` | `13.5%` | `0.0%` (0/15) | `-5.0` | `32.5 ms` | `0` |
| **`GraphJEPA-Policy` (DAgger, 0 sims)** | **`69.11%`** | **`81.4%`** | **`46.7%` (7/15)** | **`-7.2`** | **`10.8 ms`** | **`0`** |
| **`GraphJEPA-MPC` (DAgger, pure, 0 sims)** | **`67.20%`** | **`100.0%`** | **`53.3%` (8/15)** | `-105.6` | **`16.5 ms`** | **`0`** |
| `GraphJEPA-Pol + Shield (K=5)` | `92.25%` | `100.0%` | `80.0%` (12/15) | `-499.9` | `23.5 ms` | `5` |
| **`GraphJEPA-MPC + Shield (K=5)`** | **`97.81%`** | **`100.0%`** | **`93.3%` (14/15)** | **`-155.8`** | **`31.2 ms`** | **`5`** |
| `Greedy1StepSim (all 50)` *(oracle)* | `100.00%` | `100.0%` | `100.0%` (15/15) | `-400.8` | `103.8 ms` | `50` |

**Co warto podkreślić uczciwie:**
- **Bez symulacji (`0 sims`):** `GraphJEPA` bije płaskie `RL2Grid-PPO` o **`+19.7 pp`** i kończy **3.5–4× więcej pełnych miesięcy** (czyste `MPC` ma medianę **`100%`**).
- **Ze Shieldem (`K=5`):** **`97.81%` (`14/15` pełnych miesięcy)** — **10× mniej symulacji**, **3.3× szybciej** i **2.6× niższe przeciążenia** niż wyrocznia `Greedy1StepSim`.
- **Uczciwe zastrzeżenie:** `RL2Grid-PPO` uczyło się czysto *model-free* bez `obs.simulate()`, podczas gdy nasz DAgger korzystał z `obs.simulate()` w treningu. Hybryda `Counterfactual DAgger → PPO fine-tune + Shield` też osiągnęłaby wysoki wynik na `bus14`, ale **Graph-JEPA** już teraz wygrywa z czystą polityką pod względem jakości i przeciążeń (`97.8%` i `-155.8` vs `92.3%` i `-499.9`), daje jawne prognozy fizyczne pod Copilota, zmianę wag ryzyka bez retreningu i fundament pod transfer na `bus36-MO-v0` / `bus118-MOB-v0`.

---

## 4. Struktura kodu i szybkie uruchomienie

Kod leży w `src/core/` (czysty PyTorch, zero nowych zależności w `pyproject.toml`, zero zmian w `third_party/RL2Grid/`):
- `src/core/envs/graph_obs.py`, `rl2grid_env.py` — dynamiczny graf szyn i wrapper `RL2Grid`
- `src/core/agents/graph_jepa/` — `sigreg.py`, `encoder.py`, `predictor.py`, `world_model.py`, `planner.py`
- `src/core/training/` — `replay_buffer.py`, `collector.py`, `train_world_model.py`, `counterfactual.py`, `train_counterfactual.py`, `train_dagger.py`, `train_ppo_baseline.py`
- `src/core/evaluation/benchmark.py` — powtarzalny benchmark na identycznych scenariuszach

```bash
# Testy jednostkowe (16 testów)
pytest -v tests/

# 1. Offline pretrening modelu świata (bus14)
python -m core.training.train_world_model --env-id bus14 --updates 2500

# 2. Trening kontrfaktyczny + 2 rundy Online DAgger
python -m core.training.train_counterfactual --init-ckpt checkpoint/graph_jepa_bus14_d0_wm.pt
python -m core.training.train_dagger --init-ckpt checkpoint/graph_jepa_bus14_d0_causal.pt --rounds 2

# 3. Benchmark porównawczy na 15 niewidzianych scenariuszach (chronics 0..14)
python -m core.evaluation.benchmark --ckpt checkpoint/graph_jepa_bus14_d0_dagger.pt --horizon 1 --episodes 15
```
