# Text2HBM

Text2HBM transforms instructional text into PDDL.

If you use this tool, please cite:

Stoev, Teodor, Tomasz Sosnowski, and Kristina Yordanova. "A tool for automated generation of domain specific symbolic models from texts." 2023 IEEE International Conference on Pervasive Computing and Communications Workshops and other Affiliated Events (PerCom Workshops). IEEE, 2023.

## Getting Started

### Starting the Tool

To start the tool, run `main.py`:

```bash
python3 main.py
```

If this does not work, you can try executing `Text2HBMRunner.py` directly from the `Modules` folder:

```bash
python3 Modules/Text2HBMRunner.py
```

### Command-Line Help

To see all available arguments and options, run:

```bash
python3 main.py --help
```

## Testing

To verify that the tool is working correctly, execute the provided test script:

```bash
bash execute_test_run.sh
```

## Arguments

The tool expects the following positional arguments:

| Argument             | Description                                                  |
| -------------------- | ------------------------------------------------------------ |
| `input_txt_filepath` | Path to the input `.txt` file                                |
| `domain_name`        | Name of the domain                                           |
| `pddl_export`        | Path where the generated PDDL should be exported             |
| `stats_export_path`  | Path where statistics should be exported                     |
| `graph_export_dir`   | Directory where generated graph `.dot` files should be saved |
| `ccbm`               | Whether to use CCBM syntax (`True`/`False`)                  |
| `coref_resolution`   | Whether to use the coreference resolver (`True`/`False`)     |

### Coreference Resolution

When `coref_resolution` is set to `True`, the coreference-resolution microservice must be running.

Please refer to the documentation in the `CorefResolverMicroservice` directory for instructions on how to start and configure the microservice.

## Example

A typical command looks like:

```bash
python3 main.py \
    <input_txt_filepath> \
    <domain_name> \
    <pddl_export> \
    <stats_export_path> \
    <graph_export_dir> \
    <ccbm> \
    <coref_resolution>
```

For example:

```bash
python3 main.py \
    examples/instructions.txt \
    example_domain \
    output/domain.pddl \
    output/stats.json \
    output/graphs \
    False \
    False
```

Run the following command at any time to see the available arguments:

```bash
python3 main.py --help
```

## Future Work

Extending Text2HBM from procedural-constraint to state-based models is described in [Docs/FUTURE_WORK_STATE_BASED.md](Docs/FUTURE_WORK_STATE_BASED.md).
