"""Stubs for libkm's legacy 4-part-key loaders (MonkID/CellID/ElectID/UnitID,
no run id) and their old-format helpers.

WON'T PORT -- HRK decision (2026-12-14): the 4-part-key loaders are not
needed. Each function exists only so a search for the MATLAB name finds it
here; calling one raises NotImplementedError. Use the 5-key versions:

    LoadPopulationDataKey  -> population_data.load_population_data
    LoadTuningCurves(Key)  -> tuning_curves.load_tuning_curves_5key
    MatchNeuronKey         -> tuning_curves.match_neuron_5key
    ReadCellData(ByHeaders), ReadDataFileHeader -> population_data.read_cell_data_key
"""

_MSG = ("{name}: 4-part-key (legacy) loader not implemented -- HRK decided not to port the "
        "4-key loaders (2026-12-14). Use {alt} instead.")


def _stub(name, alt):
    def f(*args, **kwargs):
        raise NotImplementedError(_MSG.format(name=name, alt=alt))

    f.__name__ = f.__qualname__ = name
    f.__doc__ = f"Port stub of {name}.m (legacy 4-part key). Always raises NotImplementedError; use {alt}."
    return f


load_population_data_key = _stub("load_population_data_key", "load_population_data")  # LoadPopulationDataKey.m
load_tuning_curves = _stub("load_tuning_curves", "load_tuning_curves_5key")  # LoadTuningCurves.m
load_tuning_curves_key = _stub("load_tuning_curves_key", "load_tuning_curves_5key")  # LoadTuningCurvesKey.m
match_neuron_key = _stub("match_neuron_key", "match_neuron_5key")  # MatchNeuronKey.m
read_cell_data = _stub("read_cell_data", "read_cell_data_key")  # ReadCellData.m
read_cell_data_by_headers = _stub("read_cell_data_by_headers", "read_cell_data_key")  # ReadCellDataByHeaders.m
read_data_file_header = _stub("read_data_file_header", "read_cell_data_key")  # ReadDataFileHeader.m
