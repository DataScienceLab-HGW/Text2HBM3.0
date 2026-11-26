
import requests

# You need to start the coref resolution microservice first
# Please check the folder CorefResolverMicroservice

URL_COREF_RESOLUTION_SERVICE = "http://127.0.0.1:8000/resolve"


def apply_coref_resolution(text):

    data = {"text":text}

    response = requests.post(URL_COREF_RESOLUTION_SERVICE, json=data)
    print("### Coref API Response status:")
    # Raise an exception if the response is not successful
    if response.status_code != 200:
        raise RuntimeError(
            f"##### WARNING: COREF RESOLVER NOT WORKING\n"
            f"Status code: {response.status_code}\n"
            f"Response: {response}"
        )

    else:
        return response.json()["resolved"]
    

