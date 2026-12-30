"""Console-script launcher for the Streamlit app (`ccsu-dashboard`).

It runs `app.py` of the repository checkout the package is installed from (`pip install -e .`), as `streamlit run app.py` does:
the entry of the app (the generic tool and the sea-urchin case) is there, and it imports the package. dashboard.py cannot be run
as a script: it imports its package relatively (#61). Importing *this* module runs nothing; it only hands the path to Streamlit's
own CLI, from the checkout, where Streamlit finds the app's `.streamlit/config.toml`.
"""
import os
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "app.py"     # src/climate_change_on_sea_urchins/ -> the checkout


def main() -> None:
    if not APP.is_file():
        sys.exit(f"ccsu-dashboard runs app.py of the repository checkout, and there is none at {APP}: install the package "
                 "from a checkout with `pip install -e .`, or run `streamlit run app.py` in the checkout.")
    from streamlit.web import cli as stcli

    os.chdir(APP.parent)                                  # Streamlit reads .streamlit/config.toml (the theme) from here
    sys.argv = ["streamlit", "run", str(APP)] + sys.argv[1:]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
