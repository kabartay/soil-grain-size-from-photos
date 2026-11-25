"""File-name parsing, cameras and site groups."""

import pytest

from soilgsd.domain.errors import ConfigurationError, DataError
from soilgsd.domain.samples import Camera, match_camera, match_sample, normalise_key, site_groups

CAMERAS = [
    Camera("iPhone 14", 4032, 3024, 13.942),
    Camera("iPhone 16", 5712, 4284, 19.525),
    Camera("Motorola Edge", 4000, 1800, 11.492),
    Camera("Motorola Edge 60 Fusion", 4096, 2304, 12.465),
    Camera("Samsung A52", 9248, 6936, 26.33),
]
TEST_IDS = ["HPC_Muenster_BS6_9_0-10m", "HPC_Airbus BS6-3", "HPC_Kleinkummerfeld 9-4", "HPC_Kleinkummerfeld 18-3"]


@pytest.mark.parametrize(
    ("file_name", "camera", "sample"),
    [
        ("Motorola_Edge_F827_01.jpg", "Motorola Edge", "F827"),
        ("Motorola_Edge_60_fusion_H374_02.jpg", "Motorola Edge 60 Fusion", "H374"),
        ("Samsung_A52_H038_05.jpg", "Samsung A52", "H038"),
        ("iPhone14_HPC_Münster_BS6_9,0-10m (3).JPG", "iPhone 14", "HPC_Muenster_BS6_9_0-10m"),
        ("iPhone14_HPC_M++nster_BS6_9,0-10m (3).JPG", "iPhone 14", "HPC_Muenster_BS6_9_0-10m"),
        ("iPhone_16_HPC_Airbus BS6-3 (4).JPG", "iPhone 16", "HPC_Airbus BS6-3"),
        ("iPhone16_HPC_Kleinkummerfeld 9-4.JPG", "iPhone 16", "HPC_Kleinkummerfeld 9-4"),
        ("iPhone16_HPC_Kleinkummerfeld 18-3 (1).JPG", "iPhone 16", "HPC_Kleinkummerfeld 18-3"),
    ],
)
def test_photo_names(file_name, camera, sample):
    cam = match_camera(file_name, CAMERAS)
    assert cam.name == camera
    ids = TEST_IDS if "HPC" in file_name else ["F827", "H374", "H038"]
    assert match_sample(file_name, cam, ids) == sample


def test_effective_ppm_rescales_downsampled_photos():
    moto = CAMERAS[2]
    assert moto.effective_ppm(1600, 720) == pytest.approx(11.492 * 0.4)
    assert moto.effective_ppm(720, 1600) == moto.effective_ppm(1600, 720)
    assert CAMERAS[1].effective_ppm(5712, 4284) == pytest.approx(19.525)


def test_normalise_key():
    assert normalise_key("HPC_Münster_BS6_9,0-10m") == normalise_key("HPC_Muenster_BS6_9_0-10m")


def test_site_groups():
    ids = ["F827", "G190", "H030", "H037", "H038", "H126", "H181", "H183", "H366", "H374", "H617", "H637"]
    groups = site_groups(ids)
    assert groups["H030"] == groups["H037"] == groups["H038"]
    assert groups["H366"] == groups["H374"]
    assert groups["H617"] != groups["H637"]  # gap 20 > 12
    assert len(set(groups.values())) == 8


def test_unmatched_names_raise():
    with pytest.raises(DataError):
        match_camera("Nokia_3310_H001_01.jpg", CAMERAS)
    with pytest.raises(DataError):
        match_sample("Samsung_A52_H999_01.jpg", CAMERAS[4], ["F827"])
    with pytest.raises(DataError):
        Camera("X", 0, 10, 1.0)
    with pytest.raises(ConfigurationError):
        site_groups(["H1", "H1"])


def test_site_groups_put_odd_ids_last():
    groups = site_groups(["H100", "odd-id", "H105"])
    assert groups["H100"] == groups["H105"] == 0 and groups["odd-id"] == 1
