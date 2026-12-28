# Deriving parameters from experimental data

Many parameters are calculated from measurements rather than measured: a bed's resistance from
the mean arterial and central venous pressures and its flow, a compliance from stroke volume and
pulse pressure. A **derivations file** records each calculation: its inputs, with their values,
uncertainties and sources, the equation, and the parameters it sets. `cuflynx-derive` evaluates it,
checks the values cached in the parameters file, and with `--write` updates them.

A model's `cellml` derivations also run inside its simulation: generation embeds them in the
generated model, and its `python` derivations run beside it whenever a parameter they read is
set (see [In the generated model](#in-the-generated-model)). Either way a calibration may vary
their inputs.

## The inputs: `input_items` in obs_data

A number a derivation reads that is not a calibration target goes in the obs_data's
`input_items`, beside `data_items` and `prediction_items`. Input items are never scored, plotted or
validated against.

```json
"input_items": [
  {"data_item_name": "CVP_Smith2001", "value": 5.0, "std": 1.0, "unit": "mmHg",
   "data_reference": "Smith2001", "comment": "Table 2, supine adults"},
  {"data_item_name": "CO_Rowell1986", "value": 1e-4, "std": 1e-5, "unit": "m3_per_s",
   "data_reference": "Rowell1986", "comment": "6 L/min"}
]
```

| Key | |
|---|---|
| `data_item_name` | Required. Unique across the file's data, prediction and input items. |
| `value`, `unit` | Required. One number and its unit (a CellML unit name); a series' list of samples, or its `value_path`. |
| `data_type` | `constant` (the default) or `series`: samples `obs_dt` seconds apart, from the start of the sub-experiment. Only a python derivation reads a series. |
| `obs_dt` | A series' sample spacing in seconds. |
| `t_path`, `value_path` | A series' times and samples as `.npy` files (relative to the working directory), instead of `value`; `obs_dt` defaults to the times' mean spacing. |
| `std` | Its standard deviation. |
| `data_reference` | Where it comes from (a citation key, DOI or reference); carried into each derivation's inputs. An input item does not take `source`: one with it is refused, naming `data_reference` (a data item's `source` is still read as its `data_reference`, with a warning). |
| `comment`, `species`, `location` | Free text; not read. |
| `prob_dist_params` | The number as a distribution; not read yet. |

A derivation may also read a `data_item` with a constant value, when the same number is a
calibration target and an input (mean arterial pressure, say): then the target and the input are
one number.

A python derivation may read a series too: a `data_item` with `data_type: series`, or an
`input_item` with `data_type: series` when the trace is not a calibration target (a ventilator's
pressure, flow and volume, say, or a breath-start marker):

```json
{"data_item_name": "P_vent_case3", "data_type": "series", "unit": "cmH2O",
 "t_path": "data/case3_t.npy", "value_path": "data/case3_P.npy"}
```

## The derivations file

`<name>_derivations.json` sits beside the `<name>_parameters.json` it sets, with its CellML and
Python files next to it or below it. Paths in it are relative to it.

```json
{"derivations": [
  {"name": "R_T0",
   "inputs": {"MAP": {"data_item": "MAP"},
              "CVP": {"input_item": "CVP_Smith2001"},
              "Q":   {"parameter": "Systemic_T/Q_T0"}},
   "outputs": {"R": "Systemic_T/R_T0"},
   "cellml": "derivations/systemic_resistance.cellml",
   "comment": "the bed's resistance from its pressure drop and flow"},
  {"name": "Q_T0",
   "inputs": {"CO": {"input_item": "CO_Rowell1986"},
              "frac": {"parameter": "Systemic_T/frac"}},
   "outputs": {"Q": "Systemic_T/Q_T0"},
   "python": "derivations/derivation_funcs.py:flow_share"}]}
```

- **`inputs`** map each symbol to exactly one source: `parameter` (a path in the parameters file,
  as in `params_for_id`: `instance/variable`, `heart/lv/E_A`, `global/R`), `input_item` or
  `data_item`. Its units are the source's.
- **`outputs`** map each symbol to the parameter it sets. The parameter must be in the parameters
  file, with its units. Each parameter is set by one derivation at most.
- **Chains**: an input may be another derivation's output (above, `R_T0` reads `Q_T0`).
  Derivations run in the order their inputs need, whatever their order in the file; a loop is an
  error.
- **Method**: exactly one of `cellml` or `python`.
- **`fixed_constants`**: constants that are not inputs, such as the gas constant. A `cellml`
  derivation names constants of its CellML model, which take their initial value from the
  CellML file (see below); a `python` one gives each its `value` and `units` (see
  [A Python function](#a-python-function)). Either way, a value the parameters file gives as
  `derivation_<name>/<constant>` replaces it, in `cuflynx-derive` as in the generated model.

The structure is defined by `src/libcuflynx/schemas/derivations.schema.json`.

### A CellML derivation model (preferred)

The equation is a CellML 2.0 model. Its inputs are constants named as the input symbols (their
initial values are placeholders); its outputs are computed constants named as the output symbols.
Every constant of the model must be an input or a fixed constant: one the derivation leaves out
is an error, not its placeholder. The model may import units or components from other CellML files
beside it or below it.

A constant whose initial value is its value, such as a physical constant, is listed in the
derivation's `fixed_constants` instead of its inputs:

```json
{"name": "E_K",
 "inputs": {"T": {"input_item": "T_body"}, "K_o": {"input_item": "K_o"},
            "K_i": {"input_item": "K_i"}},
 "outputs": {"E": "membrane/E_K"},
 "cellml": "derivations/nernst.cellml",
 "fixed_constants": ["R", "F"]}
```

`R` and `F` keep the values and units the CellML file gives them. Every other constant must still
be an input, so a forgotten input is still an error. Naming a fixed constant that is not a
constant of the model (a computed constant, or no variable at all), or that is also an input, is
an error. Each derivation's result records its fixed constants with their values and units
(`fixed_constants` of the result: `{"R": {"value": 8.314, "units": "J_per_K_per_mol"}}`), and
`cuflynx-derive` prints them:

```
E_K (cellml)
  fixed constant R = 8.314 J_per_K_per_mol (from the CellML file)
  fixed constant F = 96485.0 C_per_mol (from the CellML file)
  membrane/E_K: cached -0.0897, derived -0.0897 V
```

A fixed constant may say what set its value, as `{"name": "R", "origin": "measured",
"data_reference": "[CODATA][2018][gas_constant]"}` (`origin`: `measured`, `inherited` or
`set_by_hand`; `set_by_hand` needs a `reason`). `cuflynx-derive --write` records each derived
parameter's fixed constants, with value, units and origin, in its `fixed_constants` key, and a
calibration workflow's provenance diagram draws them in a "Fixed constants of derivations" box
in the row above the derived values. A constant given as a bare name has no origin and is drawn
`unclassified`.

A number written in the equation itself (`<cn>`) needs no listing, but a named fixed constant
shows its value and units where the derivation is reviewed.

```xml
<component name="derivation">
  <variable name="MAP" units="Pa" initial_value="0"/>
  <variable name="CVP" units="Pa" initial_value="0"/>
  <variable name="Q" units="m3_per_s" initial_value="1"/>
  <variable name="R" units="J_s_per_m6"/>
  <math xmlns="http://www.w3.org/1998/Math/MathML">
    <apply><eq/><ci>R</ci>
      <apply><divide/><apply><minus/><ci>MAP</ci><ci>CVP</ci></apply><ci>Q</ci></apply>
    </apply>
  </math>
</component>
```

libCellML validates and analyses the model, and generates its Python code, which is evaluated
once. Any issue is an error, including units that do not balance in an equation. An input whose
units differ from its variable's but have the same dimension is converted (MAP in mmHg into `Pa`
above, if the model defines `mmHg`); so is an output whose parameter is in other units of the same
dimension. Units of different dimensions are an error. Implicit equations are refused: use a
Python function for those. An output that is not a finite number (a division by zero flow, say) is
an error.

You can write the model in CellML Text and convert it with physiomelinks' `cellml-text-editor`, or
edit it in PhLynx's Instance Editor (the CellML Text and Math Editor tabs) and export the
component.

### A Python function

For a calculation CellML cannot state (an implicit equation, a network solve), name a function as
`file.py:function`:

```python
def flow_share(inputs, units):
    """The flow through a bed: its share of the cardiac output."""
    return {'Q': inputs['CO'] * inputs['frac']}
```

It is called with `inputs` (`{symbol: value}`, in each source's units) and `units` (`{symbol:
units}` for the inputs and outputs), and returns `{output symbol: value}` in the output parameters'
units: it converts units itself. A template is in `funcs_user/derivation_funcs_example.py`.

The file may import a module or package kept in its own folder:

```python
import bed_helpers                  # bed_helpers.py, or a package bed_helpers/, beside this file
```

Import it with an `import` statement naming it. Copies of the model leave out a helper loaded
another way (`importlib` by name, or from another folder), and one loaded by `importlib` inside the
function is found only if the function's file also imports a helper with an `import` statement.

Each derivation file gets its own copy of its helpers, imported again whenever the file is
loaded, so two derivations may each have a helper of the same name. A helper named as a standard
library or installed module (`json.py`, or a package `numpy/` with an `__init__.py`; also `test` or
`tests`, which worked before) is refused; a plain folder of that name without one (`numpy/` holding
data files) is not a helper, as Python then imports the installed module: rename it. What is installed differs between machines, so a name can pass on
one and be refused on another. Generating the model again deletes nothing in its copies; it stops,
naming the file, when a copy left from an earlier generation would be imported in place of a
helper (an old `helper/` beside a new `helper.py`), or inside a helper package would be imported
in place of a module the package imports, or be found where the original has none (an old `helper/m/` beside a
new `helper/m.py`, or a deleted `helper/fast.py`): remove that file. With several derivations,
every copy is checked before any is written. A workflow step copying the
model into a folder that holds such a leftover stops the same way, before copying anything.
A folder the file adds to Python's module search path at its top is there again, where the file put it,
on every call of its functions, and only then; the modules imported from it are not kept
apart per file, as helpers are: like installed modules, every file shares them. Such a folder
is not copied with the model: a generated model, a bundle or an OMEX archive used where that
folder is missing stops with "No module named ...", so put helpers beside the file instead. Every copy of the model
(the generated folder, a packed workflow, a pipeline bundle) takes the helpers with it, and editing
one makes the workflow steps that use the model stale, as editing the function's file does.
Keep anything else the function reads (a data file) inside the model.

A series input's value is `{"t": ndarray, "value": ndarray}`: the sample times in seconds from the
start of the item's sub-experiment (`k * obs_dt`, as a calibration places them) and the samples,
in the item's unit (`units[symbol]`). The arrays are read-only. A `cellml` derivation that names a
series is refused.

```python
def peak_pressure_time(inputs, units):
    P = inputs['P']                     # {"t": ndarray, "value": ndarray}
    return {'t_peak': P['t'][P['value'].argmax()]}
```

A python derivation's fixed constants are entries with a `value` and `units`, which the function
reads in `inputs` and `units` as it reads an input:

```json
{"name": "Q_T0",
 "inputs": {"CO": {"input_item": "CO"}},
 "fixed_constants": [{"name": "frac", "value": 0.8, "units": "dimensionless",
                      "origin": "set_by_hand", "reason": "share of the cardiac output"}],
 "outputs": {"Q": "systemic_T/Q_T0"},
 "python": "derivations/derivation_funcs.py:flow_share"}
```

The parameters file's `derivation_<name>/<symbol>` (`derivation_Q_T0/frac`), when it has one,
replaces the `value`.

## The parameters file

A derived parameter keeps its value, as a cache every reader of the parameters file uses as it is,
names its derivation, and has origin `derived` (a leaf with `derivation` and another origin, or
none, is refused):

```json
"R_T0": {"value": 146654199.99999994, "units": "J_s_per_m6",
         "data_reference": "derived; derivation R_T0", "origin": "derived", "derivation": "R_T0"}
```

The provenance diagram of a calibration workflow marks such a value `derived`.

### When a derived parameter is calibrated

A derived value is only a calibration's start value. When a calibration fits the parameter, the
calibrated leaf has origin `calibrated` and no `derivation`: `write_calibrated_parameters` (a
workflow's `<name>_calibrated_parameters.json`) and generation with fit parameters
(`cuflynx-generate True`) both write it so. `cuflynx-derive` prints a calibrated parameter's
derived value but neither checks nor writes it, so `--write` can never overwrite a calibrated
value.

The derived value is not lost:

- the parameters file the calibration started from still has it, with its `derivation`: a
  workflow writes only the calibrated file;
- the derivations file still calculates it: `cuflynx-derive` prints it beside the calibrated value;
- each workflow step's generated parameters file (`generated.parameters_path` in its result)
  holds it as the value that step started from.

## `cuflynx-derive`

```
cuflynx-derive BVC_derivations.json --obs BVC_obs_data.json
cuflynx-derive BVC_derivations.json --obs BVC_obs_data.json --write
```

The first evaluates every derivation and prints each parameter's cached and derived value. It exits
0 when every cached value matches within a relative tolerance of 1e-9 and 1 otherwise, so a test or
CI job can run it. A parameter that names a derivation that does not set it is reported too.
`--write` writes the derived values into the parameters file, and adds `derivation` and origin
`derived` to each output parameter; every other key and parameter is kept, and a calibrated
parameter (origin `calibrated`) is left as it is. It exits 1 when a parameter still names a
derivation that does not set it, which `--write` cannot fix: remove that `derivation` key. A file or
derivation that cannot be read or evaluated is an error message and exit 2.

`--obs` may be given several times; `--parameters` names the parameters file when it is not
`<name>_parameters.json` beside the derivations file. From Python:

```python
from libcuflynx.derivations import (check_derivations, evaluate_derivations, load_derivations,
                                    read_parameters)
doc = read_parameters('BVC_parameters.json')
results = evaluate_derivations(load_derivations('BVC_derivations.json'), doc, ['BVC_obs_data.json'])
print(check_derivations(results, doc))   # [] when the cache is current
```

Each result carries its inputs with their values, units, standard deviations and sources, and its
fixed constants with their values and units, for a review page or a table.

## Packing

`pack_workflow` (and `cuflynx-calibration-workflow --pack`) copies the derivations file beside each
parameters file it packs, with the CellML and Python files it reads at the same paths relative to
it, so they go into the OMEX archive CUFLynx makes from the pack. A CellML derivation model brings
the CellML files it imports. A derivation's files must be in the derivations file's directory or
below it. A module version from a library is packed whole, with its derivations.

A study's working dir does the same: when the parameters file is copied into
`inputs/system/<date>/`, its derivations file and the files it reads are copied beside it, and an
edit to any of them makes a new dated copy.

## In the generated model

Generating a model whose parameters file has a derivations file beside it
(`<prefix>_derivations.json` beside `<prefix>_parameters.json`) puts each `cellml` derivation into
the model as a component `derivation_<name>`:

- each parameter it sets is connected from the component and is no longer a parameter of the
  model, so it follows its inputs when they change, in a calibration too. A parameter whose leaf
  has origin `calibrated` stays a parameter (its derivation only gave the starting value);
- a `parameter` input reads that parameter, or the component of the derivation that sets it;
- an `input_item` or `data_item` input, and each fixed constant, becomes a parameter of its own,
  `derivation_<name>/<symbol>` in the parameters file, in the CellML variable's units. It can be
  edited and calibrated like any other. Its value is the parameters file's when the file has it;
  otherwise the obs_data item's (from `param_id_obs_path`, converted to the variable's units, origin
  `measured`) or the fixed constant's initial value.

The derivation model is one component, written in CellML 2.0 as for `cuflynx-derive`. Its units
are added to the model's units; a unit name the module library defines must mean the same there,
or generation stops and names it.

The generated folder holds the parameters file with the derivations' own parameters, a
`<prefix>_derivations.json` with the embedded derivations, and their CellML files under
`derivations/<name>/`, so generating again from that folder gives the same model.

A `python` derivation is not embedded: the parameters it sets stay parameters of the model, and
the model's simulation helper (`get_simulation_helper`, which every run and calibration uses)
calls its function, at the start and again whenever a parameter it reads changes, before the
simulation, and sets them. Its obs_data inputs and fixed constants are parameters of their own,
`derivation_<name>/<symbol>`, as an embedded derivation's are, so they too can be edited and
calibrated. It may not read a parameter an embedded `cellml` derivation sets, which is not a
parameter of the model; make that derivation `python` too. The generated folder lists the
model's python derivations in `<prefix>_python_derivations.json`, with a copy of each function's
file, and the modules beside it that it imports, under `derivations/<name>/`.

The model needs those files to run. Its `.cellml` (and generated `.py`) names its python
derivations, in a component `cuflynx_python_derivations`, and `get_simulation_helper` refuses the
model when the JSON file or a function's file is missing. Put the files back, or generate the
model again. To copy a model, copy them too:

```python
from libcuflynx.derivations.runtime import copy_python_derivations, python_derivation_files
python_derivation_files('generated/m/m.cellml')      # the files, as absolute paths
copy_python_derivations('generated/m/m.cellml', 'elsewhere/copy.cellml')
```

Give each copied model its own folder. The `.cellml` holds the derived values at the
parameters file's inputs, so a program that cannot run the functions (PhLynx, OpenCOR) starts from
the right values, but changing an input there does not change them. A calibrated model
(`<prefix>_calibrated.cellml`) holds the derived values at the fit and runs by itself. A model
generated before libcuflynx named the derivations is not refused: generate it again.

A derivation reads constants only. For an equation of time, a state or a computed variable, write
a module.

A series input is not a parameter and cannot be calibrated: generation copies its times and
samples (from `param_id_obs_path`) into `<prefix>_python_derivations.json`, and the function gets
them on every call. Changing the value of a parameter it reads is what runs the function again
(setting the value it already has does not), so a derivation none of whose parameter inputs or
fixed constants a calibration changes runs once per simulation helper:
once on each MPI rank, however long the calibration. A slow fit from traces (seconds) costs that
once; calibrating one of its parameter inputs runs it before every simulation. To use new
traces, generate the model again.

The function runs between simulations, so its outputs cannot follow a protocol trace:
`params_to_change` giving a trace to a parameter a python derivation reads is refused. Make that
derivation a `cellml` one, which is part of the model's equations.

A gradient method cannot differentiate through the Python function, so for a calibrated
parameter a python derivation reads, the gradient of the cost, and the
sensitivities of the observables, are taken by central finite differences (step
`fd_rel_step`, relative), whatever the gradient method; the other parameters
keep the method's exact gradient.

## In a module library

A parameterisation in a module library may have derivations too: `<name>_derivations.json` beside
its `<name>_parameters.json`, in `parameterisations/<name>/`. The file names parameters as the
parameterisation does:

- a supermodule's parameterisation names a submodule's variable `lv/E_A` and a global `global/T`
  (or the plain `T`);
- a component module's parameterisation names its own variable `C` and a global `global/T` (or a
  global constant of the module by its plain name); it cannot name another instance (`a/C`).

Its derivations' own parameters (fixed constants and obs_data inputs) are under a top key
`derivation_<name>` of the parameterisation's parameters file:

```json
{
  "derivation_omega": {"ratio": {"value": 4.0, "units": "per_s", "data_reference": "..."}},
  "g": {"amp": {"value": 0.25, "units": "dimensionless", "data_reference": "..."}}
}
```

Generating a model embeds, for every instance that uses the parameterisation, its own copy of each
`cellml` derivation, as the component `<instance>__derivation_<name>`:

- its parameters are the instance's: `g/amp` of the instance `heart` is `heart/g/amp`, a component
  module `src`'s `C` is `src/C`;
- its own parameters are `<instance>/derivation_<name>/<symbol>` in the model's parameters file.
  Their value is the model file's when it has one, so one instance can be changed alone;
  otherwise the parameterisation's `derivation_<name>/<symbol>`, the obs_data item's, or the fixed
  constant's initial value, as above;
- an output whose leaf in the model's parameters file has origin `calibrated` or `set_by_hand`
  stays a parameter with that value.

`cuflynx-upgrade supermodule-instances` does not copy the `derivation_<name>` keys into a model's
parameters file. The generated folder's `<prefix>_derivations.json` holds only the model's own
derivations: generating again reads the library's from the library. Only the derivations of a
supermodule instance at the top of the module array are embedded, not those of one nested inside
another supermodule.
