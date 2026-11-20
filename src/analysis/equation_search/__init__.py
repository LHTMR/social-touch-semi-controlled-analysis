"""Equation search for the groups-of-5 outcomes.

One equation per neuron x contact type x outcome: a Gamma GLM with log link whose terms are one shape per
input (velocity, depth, area) plus at most one pair term, chosen by held-out score with a one-SE tie rule,
scored by a nested held-out R2 and tested against 19 shuffles of the outcome. Ported from the sandbox
packages eqsearch (shapes, grids, tie rule) and rf_fits_rank1 (GLM, folds, terms, selection, fit task,
shuffle test). Every setting comes from configs/equation_search.yaml; call settings.activate(load_config(path))
before any fit.
"""
