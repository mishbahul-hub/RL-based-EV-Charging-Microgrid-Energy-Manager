# ESP32 firmware contract

The ESP32 firmware is written when the hardware is built. It must behave exactly
like the software emulator (`evmg/deploy/esp32_emulator.py`), so the laptop
controller works with either one unchanged.

## Connection

- Wi-Fi, then MQTT to the laptop's broker (Mosquitto, port 1883), library `PubSubClient`.
- Client id: `esp32-microgrid`.
- Use `ArduinoJson` for the payloads below.

## Publish `microgrid/sensors` every 1 s

Read every INA219/INA226 (one per branch, each at its own I2C address), estimate
SoC by coulomb counting, and publish:

```json
{"ts": 1712345678.1, "seq": 41, "bus_v": 12.05, "failsafe": false,
 "pv":      {"v": 12.1, "i": 0.40, "p": 4.8},
 "grid":    {"v": 12.0, "i": 1.20, "p": 14.4},
 "battery": {"v": 11.9, "i": -0.30, "p": -3.6, "soc": 0.62},
 "ev": [{"v": 11.6, "i": 0.55, "p": 6.4, "soc": 0.41},
        {"v": 11.4, "i": 0.00, "p": 0.0, "soc": 0.77}]}
```

Units:
- Volts, amps and watts, as measured on the 12 V model.
- Battery `p` > 0 means charging.
- `soc` is a fraction from 0 to 1.
- `ts` may be seconds since boot. The controller does not use it for timing.

## Subscribe `microgrid/cmd`, about one message per control step

```json
{"ts": 1712345678.0, "seq": 12, "step": 40,
 "ev_duty": [0.0, 0.85],
 "bat_power_w": -3.6,
 "pv_emulation_w": 5.1,
 "grid_on": true}
```

- `ev_duty[i]`: PWM duty, 0 to 1, for EV channel i's buck converter, at about 20 kHz (`ledcWrite`). The list may be longer than the number of EV channels; ignore the extra entries.
- `bat_power_w`: battery set-point. A positive value charges the battery and a negative value discharges it. Keep it within the pack's rating and SoC limits.
- `pv_emulation_w`: in solar-emulation mode, the power the PV source should replay. Ignore it when a real panel is used.
- `grid_on`: the grid MOSFET switch.

## Rules the firmware must enforce on its own

1. **Fail-safe:** if no `cmd` arrives for 10 s, set every EV duty to 0, idle the battery and set `"failsafe": true` in the sensor messages. Resume on the next command.
2. **Local current limit:** on every branch (per-channel maximum current). Cut that channel if it is exceeded.
3. **Full or empty packs:** never charge a pack the BMS reports full, and never discharge one below its cut-off.
4. **Status display:** show the state on the OLED (SoC, powers, fail-safe).
5. **Emergency stop:** a manual switch that cuts all EV charging in hardware, independent of the firmware.

## Scaling

1 kW in the simulation is 1 W on the bench (see `evmg/deploy/scaling.py`):

| Simulation | Bench model |
|---|---|
| 7.2 kW charger | 7.2 W channel (0.6 A at 12 V) |
| 30 kWh battery | 30 Wh pack (12 V × 2.5 Ah) |

When fewer packs are wired than the simulation has EV slots, start the controller with `--hw-evs N`. The other slots are then simulated.
