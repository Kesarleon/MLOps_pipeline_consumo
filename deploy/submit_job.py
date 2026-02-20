from google.cloud import aiplatform
import argparse

def submit_custom_job(
    project_id: str,
    location: str,
    staging_bucket: str,
    display_name: str,
    container_image_uri: str,
    machine_type: str = "n1-standard-4",
    config_path: str = "config.yaml",
):
    """
    Submits a Custom Job to Vertex AI.
    """
    aiplatform.init(
        project=project_id,
        location=location,
        staging_bucket=staging_bucket,
    )

    job = aiplatform.CustomContainerTrainingJob(
        display_name=display_name,
        container_uri=container_image_uri,
    )

    job.run(
        args=["--config", config_path],
        machine_type=machine_type,
        sync=False,
    )

    print(f"Job submitted. Resource name: {job.resource_name}")
    print(
        f"View job in console: https://console.cloud.google.com/vertex-ai/locations/{location}/training/{job.resource_name.split('/')[-1]}?project={project_id}"
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Submit training job to Vertex AI.")
    parser.add_argument("--project_id", type=str, required=True, help="GCP Project ID")
    parser.add_argument("--location", type=str, default="us-central1", help="GCP Region")
    parser.add_argument("--staging_bucket", type=str, required=True, help="GCS Bucket for staging")
    parser.add_argument("--display_name", type=str, default="retail-forecasting-train", help="Job Display Name")
    parser.add_argument("--image_uri", type=str, required=True, help="URI of the Docker image (e.g., gcr.io/project/image:tag)")
    parser.add_argument("--machine_type", type=str, default="n1-standard-4", help="Machine type for training")
    parser.add_argument("--config_path", type=str, default="config.yaml", help="Path to config file (local in container or gs://)")

    args = parser.parse_args()

    submit_custom_job(
        project_id=args.project_id,
        location=args.location,
        staging_bucket=args.staging_bucket,
        display_name=args.display_name,
        container_image_uri=args.image_uri,
        machine_type=args.machine_type,
        config_path=args.config_path,
    )
