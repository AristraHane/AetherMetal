#!/usr/bin/env python3
# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""tests/metal/driver_contract.py against the Metal of an iOS system: ios_contract.py SHARED_CACHE_DIR build/TurnipMetal.bundle/TurnipMetal [--list]"""
import sys
from pathlib import Path
sys.dont_write_bytecode=True;sys.path.insert(0,str(Path(__file__).parent/'metal'))
import driver_contract as d
d.METAL,d.TOOLS='Metal.framework/Metal','MetalTools.framework/MetalTools'
sys.exit(d.main())
