from voiceguard.ssl_aasist import split_hub_path


def test_hub_paths_are_split_into_repo_and_file():
    assert split_hub_path("hf://someone/voiceguard-run3/best.pt") == ("someone/voiceguard-run3", "best.pt")
    assert split_hub_path("hf://someone/repo/folder/best.pt") == ("someone/repo", "folder/best.pt")


def test_local_paths_are_left_alone():
    assert split_hub_path("models/run3/best.pt") is None
    assert split_hub_path("Best_LA_model_for_DF") is None
