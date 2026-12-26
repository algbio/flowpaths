!!! warning "Integer generating set by default"
    If all input numbers are integers, the numbers in the generating set are integers, otherwise real numbers (`weight_type="auto"`, see [Weight type](weight-type.md)). Up to version 0.4.0 the default was `weight_type=float`: pass it to allow fractional numbers, which can give a smaller generating set.

::: flowpaths.mingenset