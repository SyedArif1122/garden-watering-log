# Third-party notices

Parts of Mizan adapt methods from **claude-trading-skills** by TraderMonty
(https://github.com/tradermonty/claude-trading-skills), used under the MIT License:

- `burst.py`: Momentum Burst score, from the `stockbee-momentum-burst-screener` skill
- `discipline.py`: market health and exposure (`market-breadth-analyzer`, `exposure-coach`),
  drawdown circuit breaker (`drawdown-circuit-breaker`) and pre-trade checklist
  (`pre-trade-discipline-gate`)

The methods were rewritten for the Pakistan Stock Exchange (PKR values, PSX's daily price limit,
Pakistan time, Mizan's own data and journal). No code depends on the original repository.

MIT License

Copyright (c) 2026 TraderMonty

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
