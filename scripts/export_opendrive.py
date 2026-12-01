import math
import os
import xml.etree.ElementTree as ET

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPT_DIR)
OUT_XODR = os.path.join(REPO_DIR, "carla", "session1_corridors.xodr")


def road_xml(road_id, name, length, x, y, hdg, pred_id=None, pred_cp="end", succ_id=None, succ_cp="start"):
    link_parts = []
    if pred_id is not None:
        link_parts.append(f'      <predecessor elementType="road" elementId="{pred_id}" contactPoint="{pred_cp}"/>')
    if succ_id is not None:
        link_parts.append(f'      <successor elementType="road" elementId="{succ_id}" contactPoint="{succ_cp}"/>')
    link_block = "    <link>\n" + "\n".join(link_parts) + "\n    </link>" if link_parts else "    <link/>"

    return f"""  <road name="{name}" length="{length:.4f}" id="{road_id}" junction="-1">
{link_block}
    <type s="0.0000" type="town"/>
    <planView>
      <geometry s="0.0000" x="{x:.4f}" y="{y:.4f}" hdg="{hdg:.8f}" length="{length:.4f}">
        <line/>
      </geometry>
    </planView>
    <elevationProfile>
      <elevation s="0.0000" a="0.0000" b="0.0000" c="0.0000" d="0.0000"/>
    </elevationProfile>
    <lateralProfile/>
    <lanes>
      <laneOffset s="0.0000" a="1.3000" b="0.0000" c="0.0000" d="0.0000"/>
      <laneSection s="0.0000">
        <center>
          <lane id="0" type="none" level="false">
            <roadMark sOffset="0.0" type="none" weight="standard" color="standard" width="0.10" laneChange="none"/>
          </lane>
        </center>
        <right>
          <lane id="-1" type="driving" level="false">
            <link/>
            <width sOffset="0.0" a="2.6000" b="0.0" c="0.0" d="0.0"/>
            <roadMark sOffset="0.0" type="none" weight="standard" color="standard" width="0.10" laneChange="both"/>
          </lane>
        </right>
      </laneSection>
    </lanes>
  </road>"""


def main():
    os.makedirs(os.path.dirname(OUT_XODR), exist_ok=True)
    # 3 connected indoor corridors matching leveled session1_carla.fbx coordinates:
    # Road 1: Left Corridor  (-26.65, -15.0) -> (-26.65, +9.0)  length=24.00m, hdg=+pi/2
    # Road 2: Top Corridor   (-26.65, +9.0)  -> (+9.20, +9.0)   length=35.85m, hdg=0.0
    # Road 3: Right Corridor (+9.20, +9.0)   -> (+9.20, -14.0)  length=23.00m, hdg=-pi/2
    roads = [
        road_xml(1, "Left_Corridor", 24.00, -26.65, -15.00, math.pi / 2.0, succ_id=2, succ_cp="start"),
        road_xml(2, "Top_Corridor", 35.85, -26.65, 9.00, 0.0, pred_id=1, pred_cp="end", succ_id=3, succ_cp="start"),
        road_xml(3, "Right_Corridor", 23.00, 9.20, 9.00, -math.pi / 2.0, pred_id=2, pred_cp="end"),
    ]

    xml_str = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<OpenDRIVE>\n'
        '  <header revMajor="1" revMinor="4" name="UniversityFloor1" version="1.00" '
        'north="18.0" south="-24.0" east="15.0" west="-35.0"/>\n'
        + "\n".join(roads)
        + "\n</OpenDRIVE>\n"
    )

    with open(OUT_XODR, "w", encoding="utf-8") as f:
        f.write(xml_str)

    # Validate XML well-formedness
    tree = ET.parse(OUT_XODR)
    root = tree.getroot()
    road_elems = root.findall("road")
    print(f"Wrote and validated {OUT_XODR} ({len(road_elems)} roads, OpenDRIVE 1.4)")


if __name__ == "__main__":
    main()
