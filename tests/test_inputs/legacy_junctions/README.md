Junction module versions the module library (physiome-modules) removed, copied from its
main at da64d066 as flat external modules in `modules/` (their default parameterisations left out), and
`junction_net`, a small model that uses five of them: `inlet_flow constant_2` into a
`2in2out_junction`, a `split_junction_simple`, a `flow_merge` and a `Min_junction`.
`junction_net_states.npz` holds its states generated as it is, by the generator that still had the
generic junction walk (libcuflynx master cb3007bd). `tests/test_junction_upgrade.py` checks the model
after `cuflynx-upgrade junctions` gives the same states, and that generating it as it is now raises
`CAInputError` naming `cuflynx-upgrade junctions`.
