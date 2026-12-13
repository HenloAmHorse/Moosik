# Moosik AAC packet trim

Based on the published Symphonia 0.5.5 package. Apply the demuxer's
gapless packet trims to the decoded PCM, after the AAC state has advanced.
Reset the PNS generator with the synthesis state so a rewind and decode
through the same priming packets reproduce the same PCM.
