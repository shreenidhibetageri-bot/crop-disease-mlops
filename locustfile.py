from locust import HttpUser, task, between, events
import os
import random


class CropAIUser(HttpUser):
    wait_time = between(1, 3)

    def on_start(self):
        test_images_dir = "data/processed/test"
        self.test_image_path = None

        if os.path.exists(test_images_dir):
            for class_folder in os.listdir(test_images_dir):
                folder_path = os.path.join(test_images_dir, class_folder)
                if os.path.isdir(folder_path):
                    images = [f for f in os.listdir(folder_path)
                              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                    if images:
                        self.test_image_path = os.path.join(folder_path, random.choice(images))
                        break

    @task(3)
    def health_check(self):
        self.client.get("/health", name="Health Check")

    @task(2)
    def get_classes(self):
        self.client.get("/classes", name="Get Classes")

    @task(1)
    def get_stats(self):
        self.client.get("/stats", name="Get Stats")

    @task(5)
    def predict_disease(self):
        if self.test_image_path and os.path.exists(self.test_image_path):
            with open(self.test_image_path, 'rb') as image_file:
                files = {'file': ('leaf.jpg', image_file, 'image/jpeg')}
                self.client.post("/predict", files=files, name="Predict Disease")


@events.test_stop.add_listener
def on_test_stop(environment, **kwargs):
    print("\n" + "="*60)
    print("CROPAI LOAD TEST COMPLETE")
    print("="*60)
    print(f"Total Requests: {environment.stats.total.num_requests}")
    print(f"Failed Requests: {environment.stats.total.num_failures}")
    print(f"Average Response Time: {environment.stats.total.avg_response_time:.2f}ms")
    print(f"Requests per Second: {environment.stats.total.current_rps:.2f}")
    print("="*60)