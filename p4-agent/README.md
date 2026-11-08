# P4 — Minimal Streamlit Demo

This is a simple local demonstration of a stepwise AI assistant.

The mock EEG system returns one of two labels:

- `no_error_so_far`
- `error_detected`

When `error_detected` is returned, the agent pauses and asks: **“Anything Wrong?”**

The user can select:

- **Yes**
- **No**
- Type an optional question or concern

If the user selects **Yes** or types a concern, the app shows a suggested revision. The user can accept it or keep the original.

## Install Streamlit

Open Terminal and run:

```bash
pip install streamlit
```

## Run the app

From inside the `p4-agent` folder, run:

```bash
streamlit run app.py
```

Streamlit will usually open the app at:

```text
http://localhost:8501
```

## Important limitation

The EEG label represents a possible perceived issue. It does not prove that the AI-generated step is objectively incorrect.
