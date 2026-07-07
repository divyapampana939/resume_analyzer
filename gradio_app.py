import os
import joblib
import pandas as pd
import gradio as gr

model_dir = "models"
model = joblib.load(os.path.join(model_dir, "logistic_model.joblib"))
scaler = joblib.load(os.path.join(model_dir, "scaler.joblib"))
encoders = joblib.load(os.path.join(model_dir, "encoders.joblib"))

le_job_role = encoders["job_role"]
le_certifications = encoders["certifications"]
le_education = encoders["education"]
le_recruiter_decision = encoders["recruiter_decision"]


def predict_decision(
    experience,
    education,
    certifications,
    job_role,
    salary_expectation,
    projects_count,
    skills_string,
):
    skill_count = len(skills_string.split(", ")) if skills_string.strip() else 0

    try:
        encoded_education = le_education.transform([education])[0]
    except ValueError:
        return "Invalid Education"

    try:
        encoded_certifications = le_certifications.transform([certifications])[0]
    except ValueError:
        return "Invalid Certification"

    try:
        encoded_job_role = le_job_role.transform([job_role])[0]
    except ValueError:
        return "Invalid Job Role"

    scaled_salary = scaler.transform([[salary_expectation]])[0][0]

    input_df = pd.DataFrame(
        [[
            experience,
            encoded_education,
            encoded_certifications,
            encoded_job_role,
            scaled_salary,
            projects_count,
            skill_count,
        ]],
        columns=[
            "Experience (Years)",
            "Education",
            "Certifications",
            "Job Role",
            "Salary Expectation ($)",
            "Projects Count",
            "Skill_Count",
        ],
    )

    prediction = model.predict(input_df)[0]
    return le_recruiter_decision.inverse_transform([prediction])[0]

job_roles_options = le_job_role.classes_.tolist()
certifications_options = le_certifications.classes_.tolist()
education_levels_options = le_education.classes_.tolist()

iface = gr.Interface(
    fn=predict_decision,
    inputs=[
        gr.Number(label="Experience (Years)", value=5),
        gr.Dropdown(education_levels_options, label="Education"),
        gr.Dropdown(certifications_options, label="Certifications"),
        gr.Dropdown(job_roles_options, label="Job Role"),
        gr.Number(label="Salary Expectation ($)", value=80000),
        gr.Number(label="Projects Count", value=3),
        gr.Textbox(label="Skills", value="Python, SQL, Machine Learning"),
    ],
    outputs="text",
    title="AI Resume Screening Predictor",
    description="Predict recruiter decision using the trained logistic regression model.",
)

iface.launch()