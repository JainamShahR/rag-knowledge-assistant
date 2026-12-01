# Debugging screenshots

Real problems found while building and testing the Streamlit app, and how each was fixed.

| # | Screenshot | Problem | Fix |
|---|---|---|---|
| 1 | ![](01-error-localhost-connection-refused.png) | `localhost refused to connect`: the Streamlit server was not running. | Start it with `streamlit run app.py` and keep that terminal open. |
| 2 | ![](02-bug-index-included-all-users-pdfs.png) | **Privacy bug:** "Build index" loaded every PDF in `data/`, not just the user's upload. The index was shared across all users through `st.cache_resource`. | Each session now builds its own private index in `st.session_state`; uploads go to a temp file, never `data/`. Sample PDFs are opt-in via a checkbox. A test proves user B cannot search user A's PDFs. |
| 3 | ![](03-error-upload-403-stale-xsrf-token.png) | `AxiosError: Request failed with status code 403` on upload, because the browser tab held an XSRF token from before the server restarted. | Hard refresh (Cmd+Shift+R) after restarting the server. |
| 4 | ![](04-bug-spinner-shown-while-streaming.png) | The "Reading 4 chunks with llama3.2:3b…" spinner stayed visible while the answer was already streaming. | Replaced the spinner with a status message that is cleared when the first token arrives. |
| 5 | ![](05-bug-wrong-citation-report-pdf.png) | The model cited `report.pdf`, a file that does not exist. It had copied the example from the prompt. | Removed the example file name from the system prompt; the model now cites the `[file: ..., page: ...]` label of each passage. |
