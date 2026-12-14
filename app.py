import html
import re

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fake Job Detector", page_icon="🔍")


@st.cache_resource
def load_model():
    return joblib.load("fake_job_model.pkl")


model = load_model()

# Warning signs common in job scams aimed at Indian freshers
WARNING_SIGNS = {
    "Asks for money": r"registration (?:fee|charge)s?|security deposit|processing fee|refundable|training fee|pay (?:rs\.?|inr|₹)\s?\d+",
    "Asks for UPI or bank details": r"\bupi\b|google ?pay|phonepe|paytm|bank (?:account )?details|\botp\b",
    "Easy online task offer": r"like (?:youtube )?videos|rate hotels|simple tasks?|part[- ]time (?:online )?(?:job|work)",
    "Unrealistic earnings": r"earn (?:up ?to )?(?:rs\.?|inr|₹)\s?[\d,]+|daily (?:income|payment|salary)|per day",
    "Moves you to a chat app": r"telegram|whats ?app",
    "Pressure or shortcuts": r"urgent(?:ly)?|limited (?:seats|slots)|no interview|direct (?:joining|selection)",
}


def clean_text(t):
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def predict(title, company, message, logo, questions, remote, salary):
    title, company, message = clean_text(title), clean_text(company), clean_text(message)
    full_text = " ".join([title, company, message, "", ""])

    # Cap the length the same way as in training
    longest = model.named_steps["prep"].named_transformers_["num"].data_max_[0]

    row = {col: "Not specified" for col in [
        "employment_type", "required_experience", "required_education",
        "industry", "function", "department"]}
    row.update({
        "full_text": full_text,
        "text_length": min(len(full_text.split()), longest),
        "telecommuting": int(remote),
        "has_company_logo": int(logo),
        "has_questions": int(questions),
        "has_salary": int(salary),
        "has_company_profile": int(bool(company)),
        "asks_money": int(bool(re.search(
            r"registration fee|security deposit|processing fee|western union|wire transfer",
            full_text, re.IGNORECASE))),
    })
    return model.predict_proba(pd.DataFrame([row]))[0, 1]


def find_signs(message):
    return [name for name, pattern in WARNING_SIGNS.items()
            if re.search(pattern, message, re.IGNORECASE)]


def highlight(message):
    combined = "|".join(f"(?:{p})" for p in WARNING_SIGNS.values())
    parts, last = [], 0
    for m in re.finditer(combined, message, re.IGNORECASE):
        parts.append(html.escape(message[last:m.start()]))
        parts.append(f"<mark>{html.escape(m.group())}</mark>")
        last = m.end()
    parts.append(html.escape(message[last:]))
    return "".join(parts).replace("\n", "<br>")


st.title("🔍 Fake Job Detector")
st.write("Paste a job post or a WhatsApp or Telegram job offer to check it for warning signs.")

title = st.text_input("Job title")
message = st.text_area("Job post or message", height=220)
company = st.text_area("About the company (leave empty if not given)", height=80)

col1, col2 = st.columns(2)
logo = col1.checkbox("Has a company logo")
questions = col1.checkbox("Asks screening questions")
remote = col2.checkbox("Work from home")
salary = col2.checkbox("Salary is mentioned")

if st.button("Check this job", type="primary"):
    if not message.strip():
        st.warning("Please paste the job post or message first.")
    else:
        score = predict(title, company, message, logo, questions, remote, salary)
        signs = find_signs(message)

        if score >= 0.5 or len(signs) >= 2:
            st.error("Looks suspicious. Please verify before you respond.")
        elif signs:
            st.warning("Be careful. One warning sign was found.")
        else:
            st.success("No strong warning signs found. Still verify the employer.")

        st.metric("Model's fake-risk score", f"{score:.0%}")

        if signs:
            st.subheader("Warning signs")
            for sign in signs:
                st.write("-", sign)
            st.markdown(highlight(message), unsafe_allow_html=True)

        st.subheader("What to do next")
        st.write("- Never pay to get a job.")
        st.write("- Check the opening on the company's official website.")
        st.write("- Report scams at cybercrime.gov.in. If you lost money, call 1930.")

st.caption("A student project. The result is a guide, not proof that a job is real or fake.")
