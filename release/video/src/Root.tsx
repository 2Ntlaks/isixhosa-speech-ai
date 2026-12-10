import { Composition } from "remotion";
import { Video, TOTAL } from "./Video";
import { TikTok, TT_TOTAL } from "./TikTok";
import { Twister, TW_TOTAL } from "./Twister";
import { Teaser, TZ_TOTAL } from "./Teaser";
import { TeaserBW, BW_TOTAL } from "./TeaserBW";
import { TeaserTest, TEST_TOTAL } from "./TeaserTest";
import { NguniV2, NGUNI_TOTAL } from "./NguniV2";

// Same film, two shapes: vertical for phones and LinkedIn, wide for GitHub and YouTube.
export const Root = () => (
  <>
    <Composition id="NguniV2Vertical" component={NguniV2} durationInFrames={NGUNI_TOTAL} fps={30} width={1080} height={1920} defaultProps={{ music: true }} />
    <Composition id="NguniV2Wide" component={NguniV2} durationInFrames={NGUNI_TOTAL} fps={30} width={1920} height={1080} defaultProps={{ music: true }} />
    <Composition id="Vertical" component={Video} durationInFrames={TOTAL} fps={30} width={1080} height={1920} />
    <Composition id="Wide" component={Video} durationInFrames={TOTAL} fps={30} width={1920} height={1080} />
    <Composition id="TikTok" component={TikTok} durationInFrames={TT_TOTAL} fps={30} width={1080} height={1920} defaultProps={{ music: true }} />
    <Composition id="TikTokVoiceOnly" component={TikTok} durationInFrames={TT_TOTAL} fps={30} width={1080} height={1920} defaultProps={{ music: false }} />
    <Composition id="Twister" component={Twister} durationInFrames={TW_TOTAL} fps={30} width={1080} height={1920} defaultProps={{ music: true }} />
    <Composition id="Teaser" component={Teaser} durationInFrames={TZ_TOTAL} fps={30} width={1080} height={1920} defaultProps={{ music: true }} />
    <Composition id="TeaserVoiceOnly" component={Teaser} durationInFrames={TZ_TOTAL} fps={30} width={1080} height={1920} defaultProps={{ music: false }} />
    <Composition id="TeaserBW" component={TeaserBW} durationInFrames={BW_TOTAL} fps={30} width={1080} height={1920} />
    <Composition id="TeaserTest" component={TeaserTest} durationInFrames={TEST_TOTAL} fps={30} width={1080} height={1920} />
    <Composition id="TwisterVoiceOnly" component={Twister} durationInFrames={TW_TOTAL} fps={30} width={1080} height={1920} defaultProps={{ music: false }} />
  </>
);
