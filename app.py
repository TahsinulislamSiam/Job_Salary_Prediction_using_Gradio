
import gradio as gr
import pandas as pd
import joblib

# Load trained model and preprocessing pipeline
model = joblib.load("best_salary_model.pkl")


def predict_salary(
    job_title,
    company_name,
    location,
    job_type,
    experience_level,
    remote_type,
    required_skills,
    job_description,
    posting_year,
    posting_month
):

    # Prepare input data
    job_text = (
        str(job_title) + " " +
        str(required_skills) + " " +
        str(job_description)
    )

    input_data = pd.DataFrame([{
        "company_name": company_name,
        "location": location,
        "job_type": job_type,
        "experience_level": experience_level,
        "remote_type": remote_type,
        "posting_year": posting_year,
        "posting_month": posting_month,
        "job_text": job_text
    }])

    # Predict salary
    prediction = model.predict(input_data)[0]

    prediction = max(0, prediction)

    return (
        f"Estimated Average Salary: "
        f"{prediction:,.2f}\n\n"
        "Note: This is an ML-based estimate, "
        "not a guaranteed salary."
    )


# Website interface
with gr.Blocks(
    theme=gr.themes.Soft(),
    title="JobScope BD - Salary Predictor"
) as demo:

    gr.Markdown(
        """
        # JobScope BD
        ### AI-Powered Job Salary Prediction

        Enter job information to estimate the average salary.
        """
    )

    with gr.Row():

        with gr.Column():

            job_title = gr.Textbox(
                label="Job Title",
                placeholder="Example: Python Developer"
            )

            company_name = gr.Textbox(
                label="Company Name",
                value="Unknown"
            )

            location = gr.Textbox(
                label="Location",
                placeholder="Example: Dhaka"
            )

            job_type = gr.Dropdown(
                choices=[
                    "Full-time",
                    "Part-time",
                    "Contract",
                    "Internship",
                    "Temporary"
                ],
                label="Job Type",
                value="Full-time"
            )

            experience_level = gr.Dropdown(
                choices=[
                    "Entry-level",
                    "Junior",
                    "Mid-level",
                    "Senior",
                    "Lead"
                ],
                label="Experience Level",
                value="Junior"
            )

            remote_type = gr.Dropdown(
                choices=[
                    "Remote",
                    "Onsite",
                    "Hybrid"
                ],
                label="Work Type",
                value="Remote"
            )

        with gr.Column():

            required_skills = gr.Textbox(
                label="Required Skills",
                placeholder="Python, Django, SQL..."
            )

            job_description = gr.Textbox(
                label="Job Description",
                lines=5,
                placeholder="Describe the job..."
            )

            posting_year = gr.Number(
                label="Posting Year",
                value=2026,
                precision=0
            )

            posting_month = gr.Number(
                label="Posting Month",
                value=12,
                precision=0
            )

    predict_button = gr.Button(
        "Predict Salary",
        variant="primary"
    )

    output = gr.Textbox(
        label="Prediction Result",
        lines=3
    )

    predict_button.click(
        fn=predict_salary,
        inputs=[
            job_title,
            company_name,
            location,
            job_type,
            experience_level,
            remote_type,
            required_skills,
            job_description,
            posting_year,
            posting_month
        ],
        outputs=output
    )

    gr.Markdown(
        """
        ---
        **JobScope BD** | Machine Learning Salary Prediction Project
        """
    )


demo.launch()
