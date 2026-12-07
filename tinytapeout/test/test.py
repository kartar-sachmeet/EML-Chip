# SPDX-License-Identifier: Apache-2.0
"""Drive the EML memory through its byte protocol and check it against eml_model.py bit for bit.

eml_model.py is copied in by `make tinytapeout-sources` from the parent project's model/.
"""

import math
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge

import eml_model as model

CLOCK_PERIOD_NS = 50  # 20 MHz, matching CLOCK_PERIOD in src/config.json
RESET_CYCLES = 10
# Each strobe level must last two cycles to pass the synchroniser; three gives margin.
STROBE_LEVEL_CYCLES = 3
BYTE_STROBE_BIT = 0
READ_LOW_BYTE_BIT = 1
BUSY_BIT = 2
MAX_BUSY_WAIT_CYCLES = 20
OPCODE_WRITE = 0b01
OPCODE_SHOW = 0b10
OPCODE_EML = 0b11
OPCODE_SHIFT = 6
CONSTANT_ONE_WORD = 0
RANDOM_OPERATIONS = 60


class EmlMemory:
    def __init__(self, dut):
        self.dut = dut

    async def send_byte(self, value):
        self.dut.ui_in.value = value
        self.dut.uio_in.value = 1 << BYTE_STROBE_BIT
        await ClockCycles(self.dut.clk, STROBE_LEVEL_CYCLES)
        self.dut.uio_in.value = 0
        await ClockCycles(self.dut.clk, STROBE_LEVEL_CYCLES)

    async def wait_until_idle(self):
        for _ in range(MAX_BUSY_WAIT_CYCLES):
            await FallingEdge(self.dut.clk)
            if not (int(self.dut.uio_out.value) >> BUSY_BIT) & 1:
                return
        raise AssertionError("busy never cleared")

    async def write(self, word, value):
        await self.send_byte((OPCODE_WRITE << OPCODE_SHIFT) | word)
        await self.send_byte(value >> 8)
        await self.send_byte(value & 0xFF)

    async def eml(self, destination, x_word, y_word):
        await self.send_byte((OPCODE_EML << OPCODE_SHIFT) | destination)
        await self.send_byte((x_word << 4) | y_word)

    async def read(self, word):
        await self.send_byte((OPCODE_SHOW << OPCODE_SHIFT) | word)
        await self.wait_until_idle()
        self.dut.uio_in.value = 0
        await FallingEdge(self.dut.clk)
        high = int(self.dut.uo_out.value)
        self.dut.uio_in.value = 1 << READ_LOW_BYTE_BIT
        await FallingEdge(self.dut.clk)
        low = int(self.dut.uo_out.value)
        self.dut.uio_in.value = 0
        return (high << 8) | low


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk, CLOCK_PERIOD_NS, unit="ns").start())
    dut.ena.value = 1
    dut.ui_in.value = 0
    dut.uio_in.value = 0
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, RESET_CYCLES)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, RESET_CYCLES)
    return EmlMemory(dut)


@cocotb.test()
async def test_word_zero_is_constant_one(dut):
    memory = await reset(dut)
    await memory.write(CONSTANT_ONE_WORD, 0x1234)
    assert await memory.read(CONSTANT_ONE_WORD) == model.ONE


@cocotb.test()
async def test_random_operations_match_model(dut):
    memory = await reset(dut)
    generator = random.Random(2026)
    shadow = {CONSTANT_ONE_WORD: model.ONE}
    for word in range(1, 16):
        value = model.to_bfloat16(generator.uniform(-4, 4) if word % 2 else 2 ** generator.uniform(-6, 6))
        await memory.write(word, value)
        shadow[word] = value
    for _ in range(RANDOM_OPERATIONS):
        destination, x_word, y_word = generator.randrange(1, 16), generator.randrange(16), generator.randrange(16)
        await memory.eml(destination, x_word, y_word)
        shadow[destination] = model.eml(shadow[x_word], shadow[y_word])
    for word in range(16):
        assert await memory.read(word) == shadow[word], f"word {word}"


# Elementary functions as eml programs: (destination, x word, y word) steps over the words.
# Word 0 is 1, word 1 holds x, word 2 holds y; results land in the last step's destination.
ELEMENTARY_PROGRAMS = {
    "e = eml(1, 1)": ([(3, 0, 0)], lambda x, y: math.e),
    "exp(x) = eml(x, 1)": ([(3, 1, 0)], lambda x, y: math.exp(x)),
    "ln(x) = eml(1, eml(eml(1, x), 1))": ([(3, 0, 1), (3, 3, 0), (3, 0, 3)], lambda x, y: math.log(x)),
    "x - y = eml(ln(x), exp(y))": (
        [(3, 0, 1), (3, 3, 0), (3, 0, 3), (4, 2, 0), (5, 3, 4)], lambda x, y: x - y),
}


@cocotb.test()
async def test_elementary_functions(dut):
    memory = await reset(dut)
    x_value, y_value = model.to_bfloat16(3.0), model.to_bfloat16(0.5)
    await memory.write(1, x_value)
    await memory.write(2, y_value)
    for name, (program, exact) in ELEMENTARY_PROGRAMS.items():
        shadow = {0: model.ONE, 1: x_value, 2: y_value}
        for destination, x_word, y_word in program:
            await memory.eml(destination, x_word, y_word)
            shadow[destination] = model.eml(shadow[x_word], shadow[y_word])
        result_word = program[-1][0]
        chip = await memory.read(result_word)
        assert chip == shadow[result_word], f"{name}: chip {chip:04x}, model {shadow[result_word]:04x}"
        expected = exact(model.to_float(x_value), model.to_float(y_value))
        dut._log.info(f"{name:36s} x=3, y=0.5: chip {model.to_float(chip):.6g}, exact {expected:.6g}")
