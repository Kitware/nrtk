Operational Risk Factors in Computer Vision
===========================================

Operational risk factors in computer vision refer to real-world conditions and system-level variables that can degrade
the performance of vision algorithms once deployed.
These risks can stem from environmental conditions, sensor limitations, data mismatches, or system integration
challenges.

.. image:: /images/risks/root_causes.png
  :width: 800px
  :alt: Root Causes of Operational Risks

.. note::

   Some operational risks arise from system-level input issues (such as metadata mismatches, labeling errors, or
   other integration defects) that do not fall directly under the five root-cause categories shown in the figure above.

The following table provides a summary of risk factors. Where applicable, a T&E guide providing a detailed example is
listed as well as functionality from NRTK that can be used to simulate the operational risk.

Some of these perturbation functions are not implemented in NRTK directly but can be simulated using the
:class:`~nrtk.impls.perturb_image.AlbumentationsPerturber`
which provides a wrapper around functionality of the `Albumentations <https://albumentations.ai/>`__ library.
The :doc:`Apply Albumentations Perturbations </examples/albumentations_perturber>` notebook shows how to use
Albumentations with NRTK.

.. warning::
   Albumentations is a third-party library wrapped by NRTK. Its perturbation
   behavior and outputs are controlled by that library, not by NRTK. Use it at
   your own risk -- NRTK does not guarantee, and is not responsible for, the
   behavior of Albumentations transforms.

Some of the risk factors listed don't have any associated functionality or documentation in NRTK but may be covered in
the future.

.. seealso::
   Follow the :doc:`T&E Guides with MAITE </tutorials/maite_testing_and_evaluation_guides>` to evaluate models
   under these conditions. For examples of applying individual perturbations, see the
   :doc:`How-To Guides </how_to_guides/index>`.

Interactive Risk Matrix
-----------------------

.. csv-table::
       :header-rows: 1
       :class: sphinx-datatable
       :name: subset-example

       "Operational Risk","NRTK Perturbation(s)","Key Parameters","Type"
       ":ref:`Burned-in Metadata <burned-in-metadata>`","MISBST1909BurnInPerturber (FMV)","text_size, line_thickness, regenerate_metadata","Data Integrity"
       ":ref:`Compressed Video Packet Loss <compressed-video-packet-loss>`","CodecMacroblockPerturber (FMV)","codec, gop_size, packet_loss_preserve_keyframes, packet_loss_mode, packet_loss_model, packet_loss_rate, packet_loss_burst_length","Data Integrity"
       ":ref:`Extreme Illumination <extreme-illumination>`","Brightness","factor","Photometric"
       ":ref:`High Frequency Vibration <high-frequency-vibration>`","Jitter (image), JitterVideoPerturber (FMV)","s_x, s_y (image); residual_rms, severity, integration_time (FMV)","Optical"
       ":ref:`Lens Water Droplet <lens-water-droplet>`","WaterDroplet","size_range, num_drops","Environment"
       ":ref:`Mist, Fog, or Snow <mist-fog-snow>`","Haze","factor, depth_map","Environment"
       ":ref:`Noise <noise-and-resolution>`","Scikit-image","seed, amount","Optical"
       ":ref:`Radial Distortion <radial-distortion>`","RadialDistortion","k (distortion coefficients)","Optical"
       ":ref:`Resolution/Optics <noise-and-resolution>`","pyBSM","f, D, p (in sensor)","Optical"
       ":ref:`Target out of Focus <target-out-of-focus>`","Defocus","w_x, w_y (strength)","Optical"
       ":ref:`Turbulence <turbulence>`","TurbulenceAperture (image), TurbulenceVideoPerturber (FMV)","altitude, D, int_time (image); path_avg_cn2, slant_range, wind_speed (FMV)","Optical"
       ":ref:`Video Codec Artifacts <video-codec-artifacts>`","CodecMacroblockPerturber (FMV)","codec, quantizer, crf, qp, bit_rate, gop_size","Data Integrity"


----


Photometric Risk Factors
------------------------

.. dropdown:: Lighting and imaging conditions that reduce image quality

  .. _extreme-illumination:

  .. rubric:: Extreme (Low / High) Illumination

  Lighting conditions and camera settings result in excessive or insufficient illumination.

  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Impact**              | Image has low contrast or dynamic range, reducing usefulness.                                    |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Target                                                                                           |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | All                                                                                              |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **NRTK Perturbation**   | :class:`~nrtk.impls.perturb_image.photometric.enhance.BrightnessPerturber`                       |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Learn More**          | :doc:`operational_risk_modules/extreme_illumination`                                             |
  +-------------------------+--------------------------------------------------------------------------------------------------+

  .. figure:: /images/risks/illumination-1.jpg
    :width: 500px

    doers-brc@kitware.com

  .. figure:: /images/risks/illumination-2.jpg
    :width: 500px

    doers-brc@kitware.com

  .. _shadows:

  .. rubric:: Shadows


  Strong shadows are cast in the target area due to direct illumination.

  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Impact**              | Features of interest in shadows may be undetectable.                                             |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Target                                                                                           |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | All                                                                                              |
  +-------------------------+--------------------------------------------------------------------------------------------------+

  .. figure:: /images/risks/shadow-1.png
    :width: 500px

    mevadata.org

  .. _glint-glare:

  .. rubric:: Glint / Glare

  Bright reflections due to lighting, target materials, or angles.

  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Impact**              | Can obscure targets and skew auto exposure or detection.                                         |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Target                                                                                           |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | All                                                                                              |
  +-------------------------+--------------------------------------------------------------------------------------------------+

  .. figure:: /images/risks/glare.png
    :width: 500px

    "A data set for airborne maritime surveillance environments",
    Ribeiro et al., IEEE Trans. Circuits & Systems for Video Technology, 2017

  .. _night-mode:

  .. rubric:: Night Mode / Low-Light Behavior

  In low light, camera may switch to monochrome or a different capture mode.

  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Impact**              | Color data lost; resolution may be reduced slightly.                                             |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Sensor                                                                                           |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | Ground, Sea                                                                                      |
  +-------------------------+--------------------------------------------------------------------------------------------------+

  .. figure:: /images/risks/night-mode-1.jpg
    :width: 500px

    mevadata.org

  .. figure:: /images/risks/night-mode-2.jpg
    :width: 500px

    mevadata.org

Geometric Risk Factors
----------------------

.. dropdown:: Spatial or perspective conditions that distort or obscure objects

  .. _look-angle-variation:

  .. rubric:: Look Angle Different from Training Data

  Operational viewpoint differs from viewpoints in training data.

  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Impact**              | Model performance degrades due to lack of viewpoint coverage.                                    |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Inferencing                                                                                      |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | UAV, WAMI, Satellite                                                                             |
  +-------------------------+--------------------------------------------------------------------------------------------------+

  No sample available.


Environment Risk Factors
------------------------

.. dropdown:: External conditions that interfere with sensing or imaging

  .. _mist-fog-snow:

  .. rubric:: Mist / Fog / Snow / Etc

  Reduced visibility conditions such as fog, mist, or blowing snow decrease contrast and obscure scene details.
  These effects commonly degrade computer-vision performance in outdoor environments by making targets harder to
  distinguish from the background.

  +---------------------------+--------------------------------------------------------------------------------------------------+
  | **Impact of Risk Factor** | Lower contrast and partial occlusion of features.                                                |
  +---------------------------+--------------------------------------------------------------------------------------------------+
  | **Root Cause**            | Optical Path                                                                                     |
  +---------------------------+--------------------------------------------------------------------------------------------------+
  | **Affected Domains**      | Ground, Sea                                                                                      |
  +---------------------------+--------------------------------------------------------------------------------------------------+
  | **NRTK Perturbation**     | :class:`~nrtk.impls.perturb_image.environment.HazePerturber`                                     |
  +---------------------------+--------------------------------------------------------------------------------------------------+
  | **Learn More**            | :doc:`operational_risk_modules/haze`                                                             |
  +---------------------------+--------------------------------------------------------------------------------------------------+

  .. figure:: /images/risks/mist.png
    :width: 500px

    *Source: mevadata.org*

  .. _lens-water-droplet:

  .. rubric:: Water Droplets on Lens

  Water droplets create localized refraction patterns that distort image regions, making targets
  harder to detect and track. These effects are particularly problematic in outdoor and maritime
  environments where lens contamination is common.

  +-------------------------+----------------------------------------------------------------------------------------------------------------------+
  | **Impact**              | Obscured or out-of-focus image regions; specularities may confuse algorithms.                                        |
  +-------------------------+----------------------------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Sensor                                                                                                               |
  +-------------------------+----------------------------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | Ground, Sea                                                                                                          |
  +-------------------------+----------------------------------------------------------------------------------------------------------------------+
  | **NRTK Perturbation**   | :class:`~nrtk.impls.perturb_image.environment.WaterDropletPerturber`                                                 |
  +-------------------------+----------------------------------------------------------------------------------------------------------------------+
  | **Learn More**          | :doc:`operational_risk_modules/water_droplets`                                                                       |
  +-------------------------+----------------------------------------------------------------------------------------------------------------------+

  .. figure:: /images/risks/droplets-2.png
    :width: 500px

    mevadata.org

  .. _lens-contamination:

  .. rubric:: Dirt / Specularities on Lens

  Obstructions or smudges on the lens surface can block parts of the scene or create bright reflective artifacts,
  especially in infrared (IR) imaging or Pan-Tilt-Zoom (PTZ) dome cameras.

  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Impact**              | Obscured or out-of-focus image regions; specularities may confuse algorithms.                    |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Sensor                                                                                           |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | Ground, Sea                                                                                      |
  +-------------------------+--------------------------------------------------------------------------------------------------+

  .. figure:: /images/risks/droplets.png
    :width: 500px

    *Source: mevadata.org*

  .. _clouds:

  .. rubric:: Clouds

  Clouds obscure targets, and may be transient or unpredictable.

  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Impact**              | Targets not visible or have reduced contrast.                                                    |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Optic Path                                                                                       |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | UAV, WAMI, Satellite                                                                             |
  +-------------------------+--------------------------------------------------------------------------------------------------+

  .. figure:: /images/risks/clouds.gif
    :width: 500px

    viratdata.org

Optical Risk Factors
--------------------

.. dropdown:: Limitations or distortions of the imaging system itself

  .. _high-frequency-vibration:

  .. rubric:: High-Frequency Vibration

  Vibrations in the sensor platform (e.g. from wind) induce jitter and blurring.

  +-------------------------+----------------------------------------------------------------------------------------------------+
  | **Impact**              | Reduced effective resolution, frame-to-frame tracking performance.                                 |
  +-------------------------+----------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Sensor                                                                                             |
  +-------------------------+----------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | Ground, Sea                                                                                        |
  +-------------------------+----------------------------------------------------------------------------------------------------+
  | **NRTK Perturbation**   | Imagery: :class:`~nrtk.impls.perturb_image.optical.otf.JitterPerturber`                            |
  |                         |                                                                                                    |
  |                         | FMV: :class:`~nrtk.impls.perturb_video.optical.JitterVideoPerturber`                               |
  +-------------------------+----------------------------------------------------------------------------------------------------+
  | **Learn More**          | :doc:`operational_risk_modules/high_frequency_vibration`                                           |
  |                         |                                                                                                    |
  |                         | :doc:`Motion jitter T&E (imagery) </examples/maite/motion_jitter>`                                 |
  |                         |                                                                                                    |
  |                         | :class:`FMV jitter API <nrtk.impls.perturb_video.optical.JitterVideoPerturber>`                    |
  +-------------------------+----------------------------------------------------------------------------------------------------+

  .. figure:: /images/risks/jitter.png
    :width: 500px

    mevadata.org

  .. _target-out-of-focus:

  .. rubric:: Target Out of Focus

  Target is out of focus (due to sensor optics settings, rather than atmospheric / environmental issues.)

  +-------------------------+----------------------------------------------------------------------------------------------------+
  | **Impact**              | Model may underperform in proportion to loss of resolution with respect to training data.          |
  +-------------------------+----------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Sensor                                                                                             |
  +-------------------------+----------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | Ground, Sea                                                                                        |
  +-------------------------+----------------------------------------------------------------------------------------------------+
  | **NRTK Perturbation**   | :class:`~nrtk.impls.perturb_image.optical.otf.DefocusPerturber`                                    |
  +-------------------------+----------------------------------------------------------------------------------------------------+
  | **Learn More**          | :doc:`operational_risk_modules/defocus`                                                            |
  +-------------------------+----------------------------------------------------------------------------------------------------+

  .. figure:: /images/risks/out-of-focus.png
    :width: 250px

    mevadata.org

  .. _noise-and-resolution:

  .. rubric:: Sensor Noise

  The sensor data exhibits noise as a result of poor lighting, high ISO settings, or overheating.

  +-------------------------+----------------------------------------------------------------------------------------------------+
  | **Impact**              | Model may underperform in proportion to density of noise in image data.                            |
  +-------------------------+----------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Sensor                                                                                             |
  +-------------------------+----------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | Ground, Sea                                                                                        |
  +-------------------------+----------------------------------------------------------------------------------------------------+
  | **NRTK Perturbation**   | :class:`~nrtk.impls.perturb_image.optical.PybsmPerturber`                                          |
  +-------------------------+----------------------------------------------------------------------------------------------------+
  | **Learn More**          | :doc:`operational_risk_modules/sensor_noise_resolution`                                            |
  +-------------------------+----------------------------------------------------------------------------------------------------+

  .. figure:: /images/risks/sensor_dark_current_sample.png
    :width: 500px

  .. _turbulence:

  .. rubric:: Atmospheric Turbulence

  Localized distortion due to atmospheric conditions.

  +-------------------------+----------------------------------------------------------------------------------------------------------------------+
  | **Impact**              | Object detection or tracking may degrade.                                                                            |
  +-------------------------+----------------------------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Optic Path                                                                                                           |
  +-------------------------+----------------------------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | Ground, Sea, UAV                                                                                                     |
  +-------------------------+----------------------------------------------------------------------------------------------------------------------+
  | **NRTK Perturbation**   | Imagery: :class:`~nrtk.impls.perturb_image.optical.otf.TurbulenceAperturePerturber`                                  |
  |                         |                                                                                                                      |
  |                         | FMV: :class:`~nrtk.impls.perturb_video.optical.TurbulenceVideoPerturber`                                             |
  +-------------------------+----------------------------------------------------------------------------------------------------------------------+
  | **Learn More**          | :doc:`operational_risk_modules/atmospheric_turbulence`                                                               |
  |                         |                                                                                                                      |
  |                         | :doc:`Atmospheric turbulence T&E (imagery) </examples/maite/atmospheric_turbulence>`                                 |
  |                         |                                                                                                                      |
  |                         | :doc:`FMV turbulence T&E </examples/maite/turbulence_video>`                                                         |
  +-------------------------+----------------------------------------------------------------------------------------------------------------------+

  .. figure:: /images/risks/turbulence.gif
    :width: 500px

    doers-brc@kitware.com

  .. _radial-distortion:

  .. rubric:: Radial Distortion / Fisheye Artifacts

  Wide-angle lenses cause distortion at the image periphery.

  +-------------------------+----------------------------------------------------------------------------------------------------------------------+
  | **Impact**              | Alters appearance and trajectory of objects.                                                                         |
  +-------------------------+----------------------------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Sensor                                                                                                               |
  +-------------------------+----------------------------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | Ground, Sea                                                                                                          |
  +-------------------------+----------------------------------------------------------------------------------------------------------------------+
  | **NRTK Perturbation**   | :class:`~nrtk.impls.perturb_image.optical.RadialDistortionPerturber`                                                 |
  +-------------------------+----------------------------------------------------------------------------------------------------------------------+
  | **Learn More**          | :doc:`operational_risk_modules/radial_distortion`                                                                    |
  +-------------------------+----------------------------------------------------------------------------------------------------------------------+

  .. figure:: /images/risks/radio-distortion.png
    :width: 500px

    mevadata.org

Data Integrity Risk Factors
---------------------------

.. dropdown:: Compromises in accuracy, consistency, or completeness of data

  .. _metadata-incorrect:

  .. rubric:: Metadata Incorrect

  Metadata stream is out of sync or contains incorrect values.

  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Impact**              | Algorithms may use incorrect models or misinterpret data.                                        |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Labeling / Operating input                                                                       |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | All                                                                                              |
  +-------------------------+--------------------------------------------------------------------------------------------------+

  No sample available.

  .. _burned-in-metadata:

  .. rubric:: Burned-in Metadata

  Metadata is overlaid directly on pixels instead of provided separately.

  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Impact**              | Obscures target pixels and confuses detection or stabilization algorithms.                       |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Sensor                                                                                           |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | All                                                                                              |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **NRTK Perturbation**   | :class:`~nrtk.impls.perturb_video.burn_in.MISBST1909BurnInPerturber`                             |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Learn More**          | :doc:`FMV burn-in T&E </examples/maite/misb_st1909_burn_in>`                                     |
  |                         |                                                                                                  |
  |                         | :doc:`FMV burn-in how-to </examples/misb_st1909_burn_in_perturber>`                              |
  +-------------------------+--------------------------------------------------------------------------------------------------+

  .. figure:: /images/risks/metadata-burn.png
    :width: 500px

    Example UAV frame from FFMPEG project

  .. _video-codec-artifacts:

  .. rubric:: Video Codec Artifacts

  Compression errors from overloaded camera processors or poor settings.

  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Impact**              | Visual glitches such as smearing or pixel corruption.                                            |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Inter-frame                                                                                      |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | Ground, Sea, UAV                                                                                 |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **NRTK Perturbation**   | :class:`~nrtk.impls.perturb_video.CodecMacroblockPerturber`                                      |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Learn More**          | :doc:`Codec macroblock how-to </examples/codec_macroblock_perturber>`                            |
  |                         |                                                                                                  |
  |                         | :doc:`Transport packet-loss T&E </examples/maite/transport_packet_loss>`                         |
  +-------------------------+--------------------------------------------------------------------------------------------------+

  .. figure:: /images/risks/video-artifacts.gif
    :width: 500px

    mevadata.org

  .. _compressed-video-packet-loss:

  .. rubric:: Compressed Video Packet Loss

  Loss of compressed video packets can corrupt decoded imagery or cause missing frames.

  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Impact**              | Corrupted or missing visual evidence and disrupted temporal context.                             |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Inter-frame                                                                                      |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | Ground, Sea, UAV                                                                                 |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **NRTK Perturbation**   | :class:`~nrtk.impls.perturb_video.CodecMacroblockPerturber`                                      |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Learn More**          | :doc:`Transport packet-loss T&E guide </examples/maite/transport_packet_loss>`                   |
  |                         |                                                                                                  |
  |                         | :doc:`Codec macroblock how-to </examples/codec_macroblock_perturber>`                            |
  +-------------------------+--------------------------------------------------------------------------------------------------+

  No sample available.

  .. _video-feed-failures:

  .. rubric:: Video Feed Failures

  Hardware or transmission issues interrupt video feed.

  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Impact**              | Causes disruption of object tracking or pipeline shutdown.                                       |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Inter-frame                                                                                      |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | Ground, Sea, UAV                                                                                 |
  +-------------------------+--------------------------------------------------------------------------------------------------+

  .. figure:: /images/risks/overheat.jpg
    :width: 500px

    Camera overheating, doers-brc@kitware.com

  .. _unstable-frame-rates:

  .. rubric:: Unstable Frame Rates

  Feed is encoded at inconsistent rates, often due to overload.

  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Impact**              | May drop or duplicate frames, confusing motion-based algorithms.                                 |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Inter-frame                                                                                      |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | Ground, Sea, UAV                                                                                 |
  +-------------------------+--------------------------------------------------------------------------------------------------+

  .. figure:: /images/risks/frame-rate.gif
    :width: 500px

    mevadata.org

  .. _shot-boundary:

  .. rubric:: Shot Boundary

  Sudden camera motion creates a new view, invalidating prior context.

  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Impact**              | Detectors and trackers need to restart.                                                          |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Root Cause**          | Inter-frame                                                                                      |
  +-------------------------+--------------------------------------------------------------------------------------------------+
  | **Affected Domains**    | Ground, Sea                                                                                      |
  +-------------------------+--------------------------------------------------------------------------------------------------+

  .. figure:: /images/risks/shot-boundary.gif
    :width: 500px

    mevadata.org

.. toctree::
   :hidden:

   Extreme (Low / High) Illumination <operational_risk_modules/extreme_illumination>
   Mist / Fog / Snow <operational_risk_modules/haze>
   Water Droplets on Lens <operational_risk_modules/water_droplets>
   High-Frequency Vibration <operational_risk_modules/high_frequency_vibration>
   Target Out of Focus <operational_risk_modules/defocus>
   Sensor Noise <operational_risk_modules/sensor_noise_resolution>
   Atmospheric Turbulence <operational_risk_modules/atmospheric_turbulence>
   Radial Distortion / Fisheye Artifacts <operational_risk_modules/radial_distortion>
