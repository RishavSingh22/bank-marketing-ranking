from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

st.set_page_config(page_title="Bank marketing: whom to phone first",
                   layout="wide")


@st.cache_data
def read(name, **kw):
    return pd.read_csv(OUT / name, **kw)


@st.cache_resource
def get_model():
    return joblib.load(ROOT / "models" / "final_lr.joblib")


models = read("test_models.csv", index_col=0)
dec = read("test_deciles.csv", index_col=0)
cut = read("score_cutoffs.csv")
lv = read("level_table.csv", keep_default_na=False, na_values=[""])

total_rows = dec["rows"].sum()
buyers_by_tenth = dec["rows"] * dec["actual_yes"]
total_buyers = buyers_by_tenth.sum()
test_yes = total_buyers / total_rows
lr = models.loc["logistic regression"]

PAGES = [
    "1. Question and main result",
    "2. Model comparison",
    "3. Ranking and call budget",
    "4. What the model uses",
    "5. Score a made-up customer",
    "6. Limits and what not to use it for",
]
page = st.sidebar.radio("Page", PAGES)
st.sidebar.caption(
    "Data: Moro, Rita & Cortez (2014), Bank Marketing, UCI Machine Learning "
    "Repository, CC BY 4.0. https://doi.org/10.24432/C5K306")

# ------------------------------------------------------------------ page 1
if page == PAGES[0]:
    st.title("Whom should the bank phone first?")
    st.write(
        "Question: using only what a bank knows *before* the first call, "
        "can we rank customers so a call team phones the likelier "
        "subscribers first? Data: phone marketing campaigns of one "
        "Portuguese bank, 2008-2010 (UCI Bank Marketing).")
    c1, c2, c3 = st.columns(3)
    c1.metric("ROC-AUC on the locked test block", f"{lr['ROC_AUC']:.3f}",
              help="0.5 = coin flip")
    c2.metric("Subscribers reached by phoning the top 20%",
              f"{lr['captures_top20']:.1%}", help="A random 20% reaches 20%")
    c3.metric("Average predicted probability vs real yes rate",
              f"{lr['avg_prob']:.3f} vs {test_yes:.3f}")

    st.subheader("What was found")
    st.markdown(
        "- A logistic regression using only pre-call information ranked "
        "customers in a **later period** about 2x better than random at a "
        "20% call budget.\n"
        "- The signal is mostly **earlier-campaign history**. Among "
        "customers without it, AUC was 0.59. A hand-written rule on that "
        "one column scored 0.64.\n"
        "- The **probabilities are about 2x too low** on the test period. "
        "Use the ranking, not the probabilities.\n"
        "- Call **duration** lifts AUC to 0.82, but it is only known after "
        "the call, so it is shown as a leak benchmark and is not usable.\n"
        "- Whether ranking pays depends on call costs and the value of a "
        "subscription. Those are not in the data (page 3).")

    st.subheader("How it was tested")
    st.markdown(
        "- The file is ordered by date but has no date column, so rows were "
        "split **by position**: the first 80% (32,940 rows, after removing "
        "12 duplicates) for every choice, the last 20% (8,236 rows) "
        "**locked** until the end and scored once.\n"
        "- Left out on purpose: call duration (unknown before the call), "
        "number of calls in the campaign, the five economy columns (they "
        "hurt on the later period), and month/weekday (rejected, see page 2).\n"
        "- Five model types were compared. The simplest, logistic "
        "regression, tied the best, so it was kept.")

# ------------------------------------------------------------------ page 2
elif page == PAGES[1]:
    st.title("Model comparison on the locked test block")
    st.dataframe(models.round(3))
    st.caption("Random pick: ROC-AUC 0.5, PR-AUC 0.308 (the test yes rate), "
               "captures 20% in its top 20%. SVM has no probabilities here.")
    fig = px.bar(models.reset_index(), x="model", y="ROC_AUC",
                 text="ROC_AUC")
    fig.update_yaxes(range=[0.5, 0.75])
    fig.update_traces(texttemplate="%{text:.3f}")
    fig.update_layout(title="ROC-AUC (axis starts at 0.5 = coin flip)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Is logistic regression really better than the others?")
    diff = pd.DataFrame({
        "comparator": ["random forest", "KNN (k=100)",
                       "decision tree (depth 5)", "SVM (rbf)"],
        "test AUC": [0.693, 0.685, 0.668, 0.626],
        "LR minus comparator, 95% interval": [
            "-0.007 to +0.008", "-0.000 to +0.017",
            "+0.016 to +0.035", "+0.054 to +0.080"],
        "reading": ["tie", "tie or marginally LR", "LR better",
                    "LR better"],
    })
    st.dataframe(diff, hide_index=True)
    st.caption(
        "Paired bootstrap over test rows (typed in from the run output of "
        "src/11_final_test.py). It covers row sampling only, not drift or "
        "variation from fitting. Comparators used untuned placeholder "
        "settings, because forward-in-time tuning showed no usable signal.")

    st.subheader("Diagnostics, not candidates")
    diag = pd.DataFrame({
        "diagnostic": ["rule: earlier success > none > earlier failure",
                       "LEAK benchmark: logistic regression + call duration"],
        "ROC-AUC": [0.641, 0.823],
        "captures in top 20%": [0.371, 0.451],
    })
    st.dataframe(diag, hide_index=True)

    st.subheader("A result that looked good and was rejected")
    st.markdown(
        "On the validation block, adding **month** raised AUC from 0.597 to "
        "0.669. On the rows whose month the model had seen in training, "
        "month made it *worse* (0.589 to 0.528). The gain came from "
        "treating unseen months (which happened to have a 20.7% yes rate) "
        "as better, not from ranking customers. Month and weekday were "
        "dropped.")

# ------------------------------------------------------------------ page 3
elif page == PAGES[2]:
    st.title("Ranking and call budget")
    d = dec.reset_index(names="tenth")
    st.write("Test customers sorted by model score and cut into ten equal "
             "groups. Tenth 1 is ranked highest.")
    long = d.melt(id_vars="tenth", value_vars=["actual_yes", "avg_pred"],
                  var_name="series", value_name="rate")
    fig = px.bar(long, x="tenth", y="rate", color="series", barmode="group",
                 category_orders={"tenth": list(d["tenth"])})
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("actual_yes = share who subscribed; avg_pred = average model "
               "score. The model ranks in the right order but every score "
               "is too low.")
    st.dataframe(d.round(3), hide_index=True)
    st.caption("history_share = share of the tenth with an earlier-campaign "
               "outcome. Tenth 1 is 100% such customers.")

    st.subheader("Does ranking pay? Try your own assumptions")
    st.warning("The cost and value below are **invented ratios**, not bank "
               "figures. Move the sliders to see when ranking helps.")
    ratio = st.slider("Value of one subscription (one call costs 1)",
                      2.0, 30.0, 10.0, 0.5)
    k = st.slider("How many tenths of the ranked list can the team phone?",
                  1, 10, 2)
    calls = dec["rows"].iloc[:k].sum()
    got = buyers_by_tenth.iloc[:k].sum()
    frac = calls / total_rows
    everyone = (total_buyers * ratio - total_rows) / total_rows * 1000
    model_profit = (got * ratio - calls) / total_rows * 1000
    random_profit = frac * everyone
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Share of subscribers reached", f"{got / total_buyers:.1%}",
              help=f"A random pick of the same size reaches {frac:.0%}")
    m2.metric("Profit per 1,000 customers, model top picks",
              f"{model_profit:,.0f}")
    m3.metric("Same budget, random picks", f"{random_profit:,.0f}")
    m4.metric("Call everyone", f"{everyone:,.0f}")
    st.markdown(
        f"On this test block {test_yes:.1%} of customers subscribed, so "
        f"calling *everyone* breaks even at a value of "
        f"**{total_rows / total_buyers:.1f}** per subscription. Above that, "
        "calling everyone beats any subset, and ranking only helps when "
        "the **number of calls is capped**. Below it, ranking helps because "
        "the average customer is not worth a call.")
    st.caption("Profit = subscribers reached x value - calls made. Computed "
               "from the tenth-level table above, so it is approximate.")

# ------------------------------------------------------------------ page 4
elif page == PAGES[3]:
    st.title("What the model uses")
    imp = read("permutation_importance.csv")
    fig = px.bar(imp.sort_values("auc_drop"), x="auc_drop", y="feature",
                 orientation="h")
    fig.update_layout(title="AUC drop when one column is shuffled "
                            "(test block)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Three columns describe earlier-campaign history (was_contacted_"
        "before, poutcome, previous) and overlap heavily, so shuffling one "
        "understates the group. Read them together: history is what the "
        "model leans on most, then job and contact type. Marital status, "
        "age, housing and loan are about zero.")

    st.subheader("Earlier-campaign outcome in the test block")
    st.dataframe(read("test_by_poutcome.csv", index_col=0).round(3))

    st.subheader("Levels of one variable")
    var = st.selectbox("Variable", [v for v in lv["variable"].unique()
                                    if v != "poutcome"])
    t = lv[lv["variable"] == var][[
        "level", "dev_rows", "dev_yes", "test_rows", "test_yes",
        "odds_x_vs_most_common"]]
    st.dataframe(t.round(3), hide_index=True)
    st.caption(
        "dev = the 32,940 development rows, test = the locked 8,236. The "
        "overall yes rate is 6.4% in dev and 30.8% in test, so compare each "
        "row with its own block. odds_x = how much the model multiplies the "
        "odds versus the most common level, other inputs fixed. These are "
        "associations in this data, not causes. Groups under a few hundred "
        "rows give shaky numbers.")

    st.subheader("What the model does to one made-up customer")
    st.dataframe(read("scenarios.csv").round(3), hide_index=True)
    st.caption("Baseline: age 40, admin, married, university degree, "
               "cellular, no earlier campaign. Scores are the model's raw "
               "output, which runs about 2x too low. Compare rows with each "
               "other.")

# ------------------------------------------------------------------ page 5
elif page == PAGES[4]:
    st.title("Score a made-up customer")
    st.warning("Demo only. Do not enter real customer data. The score is "
               "not a probability and must not drive any decision about a "
               "person.")
    skip = {("default", "yes"), ("education", "illiterate")}

    def opts(var):
        return [x for x in lv.loc[lv["variable"] == var, "level"]
                if (var, x) not in skip]

    def pick(label, var, default):
        o = opts(var)
        return st.selectbox(label, o, index=o.index(default))

    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age", 17, 98, 40)
        job = pick("Job", "job", "admin.")
        marital = pick("Marital status", "marital", "married")
        education = pick("Education", "education", "university.degree")
        default = pick("Credit in default?", "default", "no")
    with c2:
        housing = pick("Housing loan", "housing", "yes")
        loan = pick("Personal loan", "loan", "no")
        contact = pick("Contact type", "contact", "cellular")
        pout = st.selectbox(
            "Earlier campaign outcome",
            ["nonexistent", "failure", "success"],
            format_func=lambda x: {"nonexistent": "no earlier campaign",
                                   "failure": "earlier campaign: failure",
                                   "success": "earlier campaign: success"}[x])
        prev = st.number_input("Earlier contacts (used only if there was an "
                               "earlier campaign)", 1, 7, 1)
    if pout == "nonexistent":
        prev = 0
    row = {"age": age, "job": job, "marital": marital,
           "education": education, "default": default, "housing": housing,
           "loan": loan, "previous": prev,
           "was_contacted_before": pout == "success",
           "poutcome": pout, "contact": contact}
    cols = ["age", "job", "marital", "education", "default", "housing",
            "loan", "previous", "was_contacted_before", "poutcome",
            "contact"]
    X = pd.DataFrame([row])[cols]
    score = float(get_model().predict_proba(X)[:, 1][0])
    ok = cut.loc[cut["min_score"] <= score, "tenth"]
    tenth = int(ok.min()) if len(ok) else 10
    rate = float(cut.loc[cut["tenth"] == tenth, "test_actual_yes"].iloc[0])

    a1, a2, a3 = st.columns(3)
    a1.metric("Model score", f"{score:.3f}")
    a2.metric("Lands in tenth (1 = highest)", tenth)
    a3.metric("Test customers in that tenth who subscribed", f"{rate:.1%}")
    st.caption(
        "The model learned the flag was_contacted_before as almost the same "
        "as 'earlier success', so this page sets it to true only for an "
        "earlier success. The tenth and its rate describe one test window "
        "(overall yes rate 30.8%) and are not a promise about any customer. "
        "Tenth edges are arbitrary lines: a customer just below a cutoff is "
        "not meaningfully different from one just above.")

# ------------------------------------------------------------------ page 6
else:
    st.title("Limits and what not to use it for")
    st.subheader("Limits")
    st.markdown(
        "- One Portuguese bank, 2008-2010 (a financial crisis), and **one** "
        "test window.\n"
        "- The file has no date and no customer ID. Periods come from row "
        "order and months. The same person may appear in both development "
        "and test, and this cannot be checked.\n"
        "- The population shifted: customers with an earlier-campaign "
        "outcome were 6.9% of development and 40.7% of test, and the yes "
        "rate went from 6.4% to 30.8%. The cause is unknown, and part of "
        "the test AUC (0.69, against 0.60 on validation) may come from the "
        "different mix.\n"
        "- The model leans on earlier-campaign history. Without it, AUC "
        "was 0.59. A new customer base has no such history.\n"
        "- Probabilities were about 2x too low. A cutoff learned on old "
        "data would have been wrong, so use ranks or recalibrate on "
        "recent results.\n"
        "- Telephone vs cellular is mixed up with the period, because "
        "early 2008 was mostly telephone.\n"
        "- Job, education and marital status effects are associations. "
        "Housemaid and unemployed were scored lower, but their test yes "
        "rates were above average, so the data does not support that.\n"
        "- The cost and value figures are invented.\n"
        "- The test block was scored once. Its yes rate (about 31%) was "
        "seen before the final run; no features or predictions from it "
        "were used for any choice.")
    st.subheader("Must not be used for")
    st.markdown(
        "- Credit, loan, pricing, eligibility or any decision about "
        "service to a person.\n"
        "- Excluding people from offers on the basis of age, job, marital "
        "status or education without a fairness review.\n"
        "- Another bank, country or period without being re-validated.\n"
        "- Scoring real customers through this demo.")