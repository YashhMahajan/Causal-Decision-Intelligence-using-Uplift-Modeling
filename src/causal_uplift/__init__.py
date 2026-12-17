"""Decision layer on top of the prepared randomized experiments.

data -> learners -> metrics -> training/store -> scoring -> optimizer -> report
plus segments (observed lift) and experiment (power, sample ratio, balance).

Contract, enforced in `data.check_contract`: features come only from feature_spec.json, models
are fitted on the train split only, every reported metric uses the held-out test split, and all
randomness is seeded."""
