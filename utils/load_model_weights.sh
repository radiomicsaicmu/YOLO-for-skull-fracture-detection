#!/bin/bash

# create checkpoint directory
mkdir checkpoints

hf download ceram1324/fracture-detection-ct \
  --local-dir ./checkpoints/