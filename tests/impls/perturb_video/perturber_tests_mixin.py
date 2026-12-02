"""Mixin providing shared tests for PerturbVideo implementations.

Mirrors tests/impls/perturb_image/perturber_tests_mixin.py for the video domain.

This module provides ``PerturbVideoTestsMixin``, a mixin class that defines
shared contract and discovery tests for PerturbVideo implementations.

Subclasses must define:
    - ``impl_class``: the PerturbVideo implementation class under test
    - ``make_perturber()``: returns a deterministically configured instance
    - ``make_frames()``: returns at least two fresh, valid VideoFrames
      with increasing timestamps and matching image shapes and dtypes

Shared Test Cases:
    Plugin Discovery
        - Perturber is discoverable via PerturbVideo.get_impls()
    Iterator Contract
        - perturb() requires an Iterator[VideoFrame]; a plain list raises
          TypeError, while a valid iterator can be consumed, yielding VideoFrames.
    Input Validation and Lifecycle
        - Empty input, invalid frames, overlapping calls, and generator cleanup
    Call Equivalence
        - ``__call__`` and ``perturb`` yield equivalent frames
    Input Ownership and Dtype
        - Input data is unchanged, output data is independent, and dtype is preserved

``NoOpVideoPerturberTestsMixin`` adds identity tests for implementations that
support a no-op configuration. Subclasses must also define
``make_noop_perturber()``. Other implementations need not provide a no-op.

This module also provides ``ImageConversionTestsMixin``, a mixin class that
defines shared image conversion tests for PerturbVideo implementations.

Usage:
    Subclasses must define:
        - ``make_perturber()``: Returns a ready-to-use perturber instance
        - ``convert_options``: Keyword arguments passed to ``_convert_image``
        - ``restore_options``: Keyword arguments passed to ``_restore_image``
        - ``working_dtype``: Expected dtype after conversion
        - ``expected_conversion``: Expected converted values for input pixels
          ``(0.0, 0.5, 1.0)``
        - ``keeps_rgb``: Whether restoration keeps RGB output instead of
          restoring the input channel layout

Shared Test Cases:
    Conversion Values
        - Conversion follows the implementation's scaling policy
    Restored Layout and Dtype
        - Restoration returns the expected channel layout and dtype
        - Restored arrays share no memory with the original or working arrays
    Channel Layout
        - Conversion returns the expected channel layout and values
        - Converted arrays share no memory with the original array

Note: this mixin deliberately does NOT assert output frame count == input count;
that is not a universal PerturbVideo contract. Keep any equal-length assertion in
the implementation-specific test class.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import ClassVar

import numpy as np
import pytest
from smqtk_image_io.bbox import AxisAlignedBoundingBox

from nrtk.interfaces import PerturbVideo, VideoFrame
from tests.impls.perturb_video.test_perturber_utils import perturber_assertions


class PerturbVideoTestsMixin:
    """Mixin providing shared tests for PerturbVideo implementations."""

    impl_class: ClassVar[type[PerturbVideo]]

    def make_perturber(self) -> PerturbVideo:
        """Return a ready-to-use instance of ``impl_class``."""
        raise NotImplementedError

    def make_frames(self) -> list[VideoFrame]:
        """Return at least two fresh, valid frames with matching shape and dtype."""
        raise NotImplementedError

    # ========================== Plugin Discovery ==========================

    def test_plugin_discovery(self) -> None:
        """Perturber is discoverable via PerturbVideo.get_impls()."""
        assert self.impl_class in PerturbVideo.get_impls()

    # ========================== Iterator Contract =========================

    def test_perturb_requires_iterator(self) -> None:
        """``perturb`` requires an Iterator[VideoFrame], not a plain list."""
        perturber = self.make_perturber()
        # A plain list is rejected by the iterator contract.
        with pytest.raises(TypeError, match="not an iterator"):
            list(perturber(frames=self.make_frames()))  # type: ignore[arg-type]
        # A valid iterator can be consumed without error and yields VideoFrames.
        outputs = list(perturber(frames=iter(self.make_frames())))
        assert outputs
        assert all(isinstance(frame, VideoFrame) for frame in outputs)

    def test_empty_frames(self) -> None:
        """An empty video yields no frames."""
        assert list(self.make_perturber()(frames=iter([]))) == []

    @pytest.mark.parametrize(
        ("frame_index", "attribute", "invalid_value", "message"),
        [
            pytest.param(1, "timestamp", lambda f: f.timestamp, "timestamps are not increasing", id="equal-timestamps"),
            pytest.param(
                1,
                "timestamp",
                lambda f: f.timestamp - 1.0,
                "timestamps are not increasing",
                id="decreasing-timestamps",
            ),
            pytest.param(
                0,
                "image",
                lambda f: f.image.reshape(-1),
                "Frame image must have 2 or 3 dimensions",
                id="one-dimension",
            ),
            pytest.param(
                0,
                "image",
                lambda f: f.image[:, :, None, :],
                "Frame image must have 2 or 3 dimensions",
                id="four-dimensions",
            ),
            pytest.param(0, "image", lambda f: f.image[:0], "Empty frame image", id="empty-image"),
            pytest.param(
                1,
                "image",
                lambda f: f.image[:-1],
                "Sequential frame images do not have the same shape",
                id="shape-change",
            ),
            pytest.param(
                1,
                "image",
                lambda f: f.image.astype(np.float32),
                "Sequential frame images do not have the same data type",
                id="dtype-change",
            ),
        ],
    )
    def test_invalid_frames(
        self,
        frame_index: int,
        attribute: str,
        invalid_value: Callable[[VideoFrame], float | np.ndarray],
        message: str,
    ) -> None:
        """All video implementations enforce the shared frame validation rules."""
        frames = self.make_frames()
        setattr(frames[frame_index], attribute, invalid_value(frames[0]))

        perturber = self.make_perturber()
        with pytest.raises(ValueError, match=message):
            list(perturber(frames=iter(frames)))
        # A failed call must not prevent reuse of the instance.
        assert list(perturber(frames=iter(self.make_frames())))

    def test_simultaneous_perturb(self) -> None:
        """Reject overlapping calls until the first generator is exhausted."""
        perturber = self.make_perturber()
        output = perturber(frames=iter(self.make_frames()))
        output_count = 0
        try:
            for _ in output:
                output_count += 1
                with pytest.raises(
                    RuntimeError,
                    match=r"Cannot call perturb\(\) while previous perturb\(\) is incomplete",
                ):
                    next(perturber(frames=iter(self.make_frames())))
        finally:
            output.close()
        assert output_count > 0
        assert list(perturber(frames=iter(self.make_frames())))

    def test_close_releases_perturber(self) -> None:
        """Closing a partially consumed generator allows a new call."""
        perturber = self.make_perturber()
        output = perturber(frames=iter(self.make_frames()))
        next(output)
        output.close()
        assert list(perturber(frames=iter(self.make_frames())))

    def test_call_matches_perturb(self) -> None:
        """The callable interface produces the same frames as ``perturb``."""
        expected = list(self.make_perturber().perturb(frames=iter(self.make_frames())))
        assert expected
        list(
            perturber_assertions(
                perturb=self.make_perturber(),
                frames=iter(self.make_frames()),
                expecteds=iter(expected),
            ),
        )

    def test_input_ownership(self) -> None:
        """Images, annotations, and nested metadata remain independent of input."""
        frames = self.make_frames()
        for frame in frames:
            frame.boxes = [(AxisAlignedBoundingBox(min_vertex=(1, 1), max_vertex=(5, 5)), {"score": 1.0})]
            frame.additional_params["nested"] = {"values": [1, 2]}
        originals = deepcopy(frames)
        assert list(perturber_assertions(perturb=self.make_perturber(), frames=iter(frames)))
        for frame, original in zip(frames, originals, strict=True):
            assert list(frame.boxes) == list(original.boxes)
            assert frame.additional_params == original.additional_params

    # ========================== Dtype Contract ============================

    @pytest.mark.parametrize("channels", [0, 1, 3])
    @pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
    def test_output_dtype_matches_input(self, dtype: type, channels: int) -> None:
        """Frames come back in the dtype they arrived in, for uint8 and normalized floats."""

        def _as_dtype(image: np.ndarray, dtype: type) -> np.ndarray:
            if np.issubdtype(dtype, np.floating):
                return (image.astype(dtype) / np.array(255, dtype=dtype)).astype(dtype)
            return image.astype(dtype)

        frames = self.make_frames()
        for frame in frames:
            if channels == 0:
                frame.image = frame.image[:, :, 0]
            else:
                frame.image = frame.image[:, :, :channels]
        frames = [
            VideoFrame(
                image=_as_dtype(image=frame.image, dtype=dtype),
                timestamp=frame.timestamp,
                boxes=frame.boxes,
                additional_params=frame.additional_params,
            )
            for frame in frames
        ]
        assert list(perturber_assertions(perturb=self.make_perturber(), frames=iter(frames)))


class NoOpVideoPerturberTestsMixin(PerturbVideoTestsMixin):
    """Shared identity tests for video perturbers with a no-op configuration."""

    def make_noop_perturber(self) -> PerturbVideo:
        """Return an instance configured to leave pixels and annotations unchanged."""
        raise NotImplementedError

    def test_identity_operation(self) -> None:
        """No-op output preserves pixels, timestamps, and boxes."""
        frames = self.make_frames()
        for frame in frames:
            frame.boxes = [(AxisAlignedBoundingBox(min_vertex=(1, 1), max_vertex=(5, 5)), {"score": 1.0})]
            frame.additional_params["nested"] = {"values": [1, 2]}
        results = list(perturber_assertions(perturb=self.make_noop_perturber(), frames=iter(frames)))

        for original, result in zip(frames, results, strict=True):
            np.testing.assert_array_equal(result.image, original.image)
            assert result.timestamp == original.timestamp
            assert list(result.boxes) == list(original.boxes)
            for key, value in original.additional_params.items():
                assert result.additional_params[key] == value


class ImageConversionTestsMixin:
    """Mixin providing shared image conversion tests for PerturbVideo implementations.

    See module docstring for full list of shared test cases and usage instructions.

    Attributes:
        convert_options: Keyword arguments passed to ``_convert_image``.
        restore_options: Keyword arguments passed to ``_restore_image``.
        working_dtype: Expected dtype after conversion.
        expected_conversion: Expected converted values for input pixels
            ``(0.0, 0.5, 1.0)``.
        keeps_rgb: Whether restoration keeps RGB output instead of restoring
            the input channel layout.
    """

    convert_options: ClassVar[dict[str, bool]]
    restore_options: ClassVar[dict[str, bool]]
    working_dtype: ClassVar[type]
    expected_conversion: ClassVar[tuple[float, float, float]]
    keeps_rgb: ClassVar[bool]

    def make_perturber(self) -> PerturbVideo:
        """Return the implementation under test."""
        raise NotImplementedError

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_conversion_values(self, dtype: type) -> None:
        """Conversion follows the implementation's scaling policy."""
        perturber = self.make_perturber()
        original = np.array([[0.0, 0.5, 1.0]], dtype=dtype)

        working = perturber._convert_image(
            image=original,
            **self.convert_options,
        )

        values = working[0] if working.ndim == 2 else working[0, :, 0]
        assert working.dtype == self.working_dtype
        assert np.array_equal(values, self.expected_conversion)
        assert not np.shares_memory(working, original)

    @pytest.mark.parametrize("shape", [(7, 9), (7, 9, 1), (7, 9, 3)])
    @pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
    def test_restored_layout_and_dtype(
        self,
        shape: tuple[int, ...],
        dtype: type,
    ) -> None:
        """Restoration follows the channel policy and returns an independent copy."""
        perturber = self.make_perturber()
        original = np.ones(shape=shape, dtype=dtype)

        working = perturber._convert_image(
            image=original,
            **self.convert_options,
        )
        restored = perturber._restore_image(
            image=working,
            original_image=original,
            **self.restore_options,
        )

        expected_shape = (*shape[:2], 3) if self.keeps_rgb else shape
        assert restored.shape == expected_shape
        assert restored.dtype == original.dtype
        expected = original
        if self.keeps_rgb:
            if expected.ndim == 2:
                expected = expected[:, :, None]
            if expected.shape[2] == 1:
                expected = np.repeat(expected, 3, axis=2)

        assert np.array_equal(restored, expected)
        assert not np.shares_memory(restored, original)
        assert not np.shares_memory(restored, working)

    @pytest.mark.parametrize("convert_to_rgb", [True, False])
    @pytest.mark.parametrize(
        ("pixels", "rgb_pixels"),
        [
            ([[10, 20]], [[[10, 10, 10], [20, 20, 20]]]),
            ([[[10], [20]]], [[[10, 10, 10], [20, 20, 20]]]),
            ([[[10, 20, 30]]], [[[10, 20, 30]]]),
        ],
    )
    def test_conversion_channel_layout(
        self,
        pixels: list,
        rgb_pixels: list,
        convert_to_rgb: bool,
    ) -> None:
        original = np.array(pixels, dtype=np.uint8)
        expected = np.array(
            rgb_pixels if convert_to_rgb else pixels,
            dtype=self.working_dtype,
        )

        converted = self.make_perturber()._convert_image(
            image=original,
            convert_to_rgb=convert_to_rgb,
        )

        assert np.array_equal(converted, expected)
        assert not np.shares_memory(converted, expected)
        assert converted.dtype == self.working_dtype
        assert not np.shares_memory(converted, original)
