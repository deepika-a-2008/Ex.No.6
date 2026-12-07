# Ex.No.6 AI-Assisted Programming and Debugging

**Date: 07-12-2026** 
**Register no.: 212225040058**

## Aim
To write and run Python code that talks to more than one AI tool through their APIs, compares what they give back, and turns the comparison into useful insights. Using the persona pattern, I also generate code in Python, C and Java for one small application, then find bugs, optimise it, explain the complexity, write unit tests, and finally compare manual coding with AI-assisted coding.

## AI Tools Used
- ChatGPT (OpenAI API, `gpt-4o-mini`)
- Google Gemini (Gemini API, `gemini-1.5-flash`)
- Python 3, GCC, JDK 17 for running and testing

(Model names can be changed in the script if your key has access to something else.)

---

## 1. Application chosen
I picked something from my own project area, weather forecasting (VISHWAS, forecast bust detection). A forecast "bust" is when the forecast is badly wrong compared to what really happened. For this experiment I kept it small:

> Given the forecasts from several ensemble members and the observed values, calculate the RMSE of the ensemble mean and say whether the forecast is a bust (RMSE greater than a threshold).

It's simple enough to write in three languages, but it still has enough edge cases (empty input, mismatched lengths) to find bugs in.

## 2. Persona pattern prompt
> You are a senior developer who builds weather forecast verification tools. You write clean, well commented code and you always think about bad input. Write a function `detect_bust(members, obs, threshold)` that takes a list of ensemble member forecasts (each a list of floats) and a list of observations, computes the RMSE of the ensemble mean against the observations, and returns whether it is a bust (RMSE > threshold) along with the RMSE. Give the code only, then two lines on its time complexity.

The same prompt was sent to both tools. For C and Java I changed only the language name.

---

## 3. Python program that calls multiple AI tools and compares them

```python
# compare_ai.py
# Sends the same persona prompt to two AI APIs, checks the code they return,
# and prints a small comparison table.
# Set OPENAI_API_KEY and GEMINI_API_KEY as environment variables first.

import os
import re
import time
import json
import requests

PERSONA = (
    "You are a senior developer who builds weather forecast verification tools. "
    "You write clean, well commented code and you always think about bad input."
)

TASK = (
    "Write a Python function detect_bust(members, obs, threshold). members is a list "
    "of ensemble forecasts (each a list of floats), obs is a list of observed values. "
    "Compute the RMSE of the ensemble mean against obs and return (is_bust, rmse) "
    "where is_bust means rmse > threshold. Give the code only, then two lines on "
    "time complexity."
)


def ask_openai(prompt):
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set")
    r = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": PERSONA},
                {"role": "user", "content": prompt},
            ],
        },
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def ask_gemini(prompt):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY not set")
    url = ("https://generativelanguage.googleapis.com/v1beta/models/"
           f"gemini-1.5-flash:generateContent?key={key}")
    r = requests.post(
        url,
        json={"contents": [{"parts": [{"text": PERSONA + "\n\n" + prompt}]}]},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


def extract_code(text):
    # pull out the first ```python ... ``` block, otherwise use everything
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def analyse(name, text, seconds):
    code = extract_code(text)
    try:
        compile(code, name, "exec")
        syntax_ok = True
    except SyntaxError:
        syntax_ok = False
    return {
        "tool": name,
        "time_s": round(seconds, 2),
        "lines": len(code.strip().splitlines()),
        "syntax_ok": syntax_ok,
        "has_docstring": '"""' in code,
        "checks_bad_input": "raise" in code or "ValueError" in code,
        "uses_sqrt": "sqrt" in code or "** 0.5" in code,
    }


def main():
    tools = {"ChatGPT": ask_openai, "Gemini": ask_gemini}
    results = []

    for name, fn in tools.items():
        try:
            start = time.time()
            reply = fn(TASK)
            results.append(analyse(name, reply, time.time() - start))
            with open(f"{name.lower()}_output.txt", "w") as f:
                f.write(reply)
        except Exception as e:
            print(f"{name} skipped: {e}")

    if not results:
        print("No tool responded, check your API keys.")
        return

    print(f"{'Tool':<10}{'Time(s)':<9}{'Lines':<7}{'Syntax':<8}{'Docstr':<8}{'Checks':<8}{'sqrt'}")
    for r in results:
        print(f"{r['tool']:<10}{r['time_s']:<9}{r['lines']:<7}{str(r['syntax_ok']):<8}"
              f"{str(r['has_docstring']):<8}{str(r['checks_bad_input']):<8}{r['uses_sqrt']}")

    # simple insights
    print("\nInsights")
    fastest = min(results, key=lambda r: r["time_s"])
    print("- Fastest response:", fastest["tool"])
    for r in results:
        if not r["checks_bad_input"]:
            print(f"- {r['tool']} does not validate input, needs manual fixing")
        if not r["uses_sqrt"]:
            print(f"- {r['tool']} may be returning MSE instead of RMSE, check this")

    with open("comparison.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
```

**How it works:** it sends the same prompt to both APIs, saves each raw reply to a text file, checks if the returned code compiles, and looks for a few quality signs (docstring, input checks, square root). The result is written to `comparison.json` and printed as a table with a few automatic insights.

---

## 4. First code generated by the AI (before my fixes)

### Python (first version)
```python
def detect_bust(members, obs, threshold):
    n = len(obs)
    mean = [sum(m[i] for m in members) / len(members) for i in range(n)]
    err = sum((mean[i] - obs[i]) ** 2 for i in range(n)) / n
    return err > threshold, err
```

### Bugs I found
| # | Bug | Why it matters |
|---|---|---|
| 1 | It returns the mean squared error, not the RMSE (no square root) | Threshold gets compared on the wrong scale, so bust results are wrong |
| 2 | Empty `members` or `obs` gives `ZeroDivisionError` | Program crashes instead of giving a clear message |
| 3 | No check that each member has the same length as `obs` | Gives `IndexError` or silently wrong answers |
| 4 | `len(members)` is recalculated inside the loop | Small waste, repeated n times |
| 5 | Indexing `m[i]` across all members for every i | Slower and harder to read than zipping the columns |

---

## 5. Final corrected and optimised code

### Python
```python
import math


def detect_bust(members, obs, threshold):
    """Return (is_bust, rmse) for an ensemble forecast.

    members   : list of forecasts, each a list of floats
    obs       : list of observed values
    threshold : bust if RMSE of the ensemble mean is greater than this
    """
    if not members or not obs:
        raise ValueError("members and obs must not be empty")
    n = len(obs)
    if any(len(m) != n for m in members):
        raise ValueError("every member must have the same length as obs")

    k = len(members)
    total = 0.0
    for column, o in zip(zip(*members), obs):
        diff = sum(column) / k - o
        total += diff * diff

    rmse = math.sqrt(total / n)
    return rmse > threshold, rmse
```

### C
```c
#include <stdio.h>
#include <math.h>

/* members is k rows x n columns (row-major), obs has n values.
   Returns the RMSE of the ensemble mean, or -1.0 if the input is bad. */
double bust_rmse(const double *members, int k, const double *obs, int n)
{
    if (members == NULL || obs == NULL || k <= 0 || n <= 0)
        return -1.0;

    double total = 0.0;
    for (int i = 0; i < n; i++) {
        double s = 0.0;
        for (int j = 0; j < k; j++)
            s += members[j * n + i];
        double diff = s / k - obs[i];
        total += diff * diff;
    }
    return sqrt(total / n);
}

int main(void)
{
    double members[2][2] = {{10, 10}, {20, 20}};
    double obs[2] = {10, 10};
    double threshold = 3.0;

    double rmse = bust_rmse(&members[0][0], 2, obs, 2);
    printf("RMSE = %.2f, bust = %s\n", rmse, rmse > threshold ? "YES" : "NO");
    return 0;
}
```
Compile and run: `gcc bust.c -o bust -lm && ./bust`

### Java
```java
public class BustDetector {

    public static double rmse(double[][] members, double[] obs) {
        if (members == null || obs == null || members.length == 0 || obs.length == 0)
            throw new IllegalArgumentException("members and obs must not be empty");

        int k = members.length;
        int n = obs.length;
        for (double[] m : members)
            if (m.length != n)
                throw new IllegalArgumentException("length mismatch");

        double total = 0.0;
        for (int i = 0; i < n; i++) {
            double s = 0.0;
            for (double[] m : members)
                s += m[i];
            double diff = s / k - obs[i];
            total += diff * diff;
        }
        return Math.sqrt(total / n);
    }

    public static boolean isBust(double[][] members, double[] obs, double threshold) {
        return rmse(members, obs) > threshold;
    }

    public static void main(String[] args) {
        double[][] members = {{10, 10}, {20, 20}};
        double[] obs = {10, 10};
        double r = rmse(members, obs);
        System.out.printf("RMSE = %.2f, bust = %s%n", r, isBust(members, obs, 3.0) ? "YES" : "NO");
    }
}
```

**Expected output (all three):** `RMSE = 5.00, bust = YES`

---

## 6. Time and space complexity
Let `k` = number of ensemble members and `n` = number of time steps.

| Version | Time | Space |
|---|---|---|
| First (buggy) Python | O(k·n) | O(n) for the mean list |
| Final Python | O(k·n) | O(k) for one column at a time |
| C / Java | O(k·n) | O(1) extra |

Every value has to be looked at once, so O(k·n) cannot be improved. What I improved was the extra memory (no full mean list) and the repeated `len()` calls.

---

## 7. Unit tests

### Python (`test_bust.py`)
```python
import unittest
from bust import detect_bust


class TestDetectBust(unittest.TestCase):

    def test_perfect_forecast(self):
        bust, rmse = detect_bust([[10, 12], [10, 12]], [10, 12], 1.0)
        self.assertFalse(bust)
        self.assertAlmostEqual(rmse, 0.0)

    def test_large_error_is_bust(self):
        bust, rmse = detect_bust([[10, 10], [20, 20]], [10, 10], 3.0)
        self.assertTrue(bust)
        self.assertAlmostEqual(rmse, 5.0)

    def test_equal_to_threshold_is_not_bust(self):
        bust, _ = detect_bust([[10, 10], [20, 20]], [10, 10], 5.0)
        self.assertFalse(bust)

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            detect_bust([], [], 1.0)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            detect_bust([[1, 2, 3]], [1, 2], 1.0)


if __name__ == "__main__":
    unittest.main()
```
Run: `python -m unittest test_bust.py -v`

### Java (JUnit 5)
```java
import static org.junit.jupiter.api.Assertions.*;
import org.junit.jupiter.api.Test;

class BustDetectorTest {
    @Test
    void largeErrorIsBust() {
        double[][] m = {{10, 10}, {20, 20}};
        assertTrue(BustDetector.isBust(m, new double[]{10, 10}, 3.0));
        assertEquals(5.0, BustDetector.rmse(m, new double[]{10, 10}), 1e-9);
    }

    @Test
    void perfectForecastIsNotBust() {
        double[][] m = {{10, 12}, {10, 12}};
        assertFalse(BustDetector.isBust(m, new double[]{10, 12}, 1.0));
    }

    @Test
    void emptyInputThrows() {
        assertThrows(IllegalArgumentException.class,
                     () -> BustDetector.rmse(new double[0][0], new double[0]));
    }
}
```

### C (simple assert test)
```c
#include <assert.h>
#include <math.h>
/* link with bust.c, remove main() from bust.c or compile with -Dmain=app_main */
double bust_rmse(const double *, int, const double *, int);

int main(void) {
    double m[2][2] = {{10, 10}, {20, 20}};
    double o[2] = {10, 10};
    assert(fabs(bust_rmse(&m[0][0], 2, o, 2) - 5.0) < 1e-9);
    assert(bust_rmse(NULL, 2, o, 2) == -1.0);
    return 0;
}
```

**Test result:** all tests passed after the fixes. The first AI version failed the empty input, length mismatch and RMSE tests, which is how bugs 1 to 3 showed up.

---

## 8. Observations on the AI output
- Both tools produced code that ran for the normal case, but neither handled bad input in the first attempt.
- ChatGPT's version returned the mean squared error and called it RMSE until I asked again with "use the square root". Gemini's version included the square root but had no docstring and no input checks. I had to merge ideas from both.
- Both explained complexity correctly as O(k·n).
- The C and Java versions came out more carefully than the Python one (C already checked for NULL pointers), probably because those languages punish mistakes more.
- Asking for "think about bad input" in the persona made a visible difference. Without it, the code was shorter and had no checks at all.

## 9. Manual coding vs AI-assisted coding

| Point | Manual coding | AI-assisted coding |
|---|---|---|
| Time to first working version | About 20 to 25 minutes | Under 2 minutes |
| Correctness at first try | Better on logic since I thought it through | Looked right but had a hidden mistake (MSE vs RMSE) |
| Edge cases | Only if I remember to think about them | Missed unless asked in the prompt |
| Code style and comments | Depends on me | Usually neat, well commented |
| Learning value | High, I understand every line | Lower unless I read and test it carefully |
| Multi-language (Python, C, Java) | Slow, I need to recall syntax | Very fast, good for first drafts |
| Debugging effort | Moderate | Needs careful review, errors can be hard to spot because the code looks confident |

## 10. Code quality analysis

| Criteria | First AI code | Final fixed code |
|---|:-:|:-:|
| Correctness | 2 / 5 | 5 / 5 |
| Readability | 3 / 5 | 5 / 5 |
| Error handling | 1 / 5 | 5 / 5 |
| Efficiency | 3 / 5 | 4 / 5 |
| Test coverage | 0 / 5 | 4 / 5 |
| Documentation | 2 / 5 | 4 / 5 |

## 11. Conclusion
AI tools are very good at giving a quick starting point in several languages, and using the persona pattern gave noticeably more careful code than a plain prompt. But the code cannot be trusted just because it runs. In this experiment the AI output had a wrong formula and missing input checks, and I only caught them by reading the code and writing tests. The best way of working was to let the AI write the first draft, then review it manually, fix the bugs, optimise and test it. Comparing two AI tools also helped, since each one covered a gap the other left.

## Result
The corresponding prompt was executed successfully, and the Python script, the C and Java programs, and the unit tests ran as expected.
