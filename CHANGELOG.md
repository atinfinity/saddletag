# Changelog

## [0.8.4](https://github.com/atinfinity/saddletag/compare/v0.8.3...v0.8.4) (2026-12-28)


### Bug Fixes

* Tracker が予測した四隅で読めないとき、画像に合わせ直してもう一度読む ([#271](https://github.com/atinfinity/saddletag/issues/271)) ([26e60a0](https://github.com/atinfinity/saddletag/commit/26e60a02c8c419deac0e72da2c451ea471b7d037))
* 暗い周りの小さくぼけたタグで、姿勢の誤差の見積もりが小さすぎるのを直す ([#267](https://github.com/atinfinity/saddletag/issues/267)) ([96a2daf](https://github.com/atinfinity/saddletag/commit/96a2daf5e366277b2ef817537def48f5a5f0aa16))
* 短い直線のブレをただのぼけと読み違えて、向きがずれるのを直す ([#269](https://github.com/atinfinity/saddletag/issues/269)) ([8ab5f35](https://github.com/atinfinity/saddletag/commit/8ab5f35b3b0d910da9da6fb854dfc8a051cbfd42))


### Performance Improvements

* 直線ブレの画像の検出を約 35% 速くする ([#274](https://github.com/atinfinity/saddletag/issues/274)) ([a42d11d](https://github.com/atinfinity/saddletag/commit/a42d11da3645597b806e3962f910fd9c9bf87676))

## [0.8.3](https://github.com/atinfinity/saddletag/compare/v0.8.2...v0.8.3) (2026-12-27)


### Bug Fixes

* 周りが暗い直線のブレをただのぼけと読み違えて、向きと奥行きがずれるのを直す ([#261](https://github.com/atinfinity/saddletag/issues/261)) ([37605c2](https://github.com/atinfinity/saddletag/commit/37605c2865d0fcd85a88458e7a7dc28ebc681230))
* 小さいタグで、向きを取り違えても曖昧の印が付かないことがあるのを直す ([#259](https://github.com/atinfinity/saddletag/issues/259)) ([0f05224](https://github.com/atinfinity/saddletag/commit/0f05224430c6418069a726d70b234d9c3683a94e))

## [0.8.2](https://github.com/atinfinity/saddletag/compare/v0.8.1...v0.8.2) (2026-12-27)


### Bug Fixes

* pose_cov() の並進の見積もりを実際の誤差に近づける ([#258](https://github.com/atinfinity/saddletag/issues/258)) ([6fda81f](https://github.com/atinfinity/saddletag/commit/6fda81f7bfb9812015c1085fb3f0e4c0b55bade8))
* 強くぼけたタグを直線のブレと読み違えて向きがずれるのを直す ([#254](https://github.com/atinfinity/saddletag/issues/254)) ([b064a74](https://github.com/atinfinity/saddletag/commit/b064a745b1df8faf8d8976fcf1e11166369dedae))

## [0.8.1](https://github.com/atinfinity/saddletag/compare/v0.8.0...v0.8.1) (2026-12-27)


### Bug Fixes

* ソース配布ファイルを PyPI の求める pax 形式で作る ([#251](https://github.com/atinfinity/saddletag/issues/251)) ([a61d0b9](https://github.com/atinfinity/saddletag/commit/a61d0b923fc175c391f8dbbafbea1b8a3257ccc8))
* ゆるい波の紙を円筒として合わせない ([#247](https://github.com/atinfinity/saddletag/issues/247)) ([03701fb](https://github.com/atinfinity/saddletag/commit/03701fbeae6d8519d4da382dccdbb17f0475d0e7))
* 余白が狭く周りが暗いタグの奥行きが遠く出るのを直す ([#252](https://github.com/atinfinity/saddletag/issues/252)) ([b2eaa74](https://github.com/atinfinity/saddletag/commit/b2eaa748bf91f1830496a9513b650ce710ccbd32))

## [0.8.0](https://github.com/atinfinity/saddletag/compare/v0.7.0...v0.8.0) (2026-12-26)


### Features

* 80° 前後に傾いたタグを引き伸ばして読む tilted="steep" を足す ([#238](https://github.com/atinfinity/saddletag/issues/238)) ([e03627f](https://github.com/atinfinity/saddletag/commit/e03627f089e5225600aa7b66238307a7c9248bd6))
* 姿勢の誤差の見積もり pose_cov を足す ([#239](https://github.com/atinfinity/saddletag/issues/239)) ([e631919](https://github.com/atinfinity/saddletag/commit/e6319194c6a0cc2f735c55138d7492eba207c4fc))
* 曲がった紙のタグで、pose() が曲がった面から求めた姿勢を返す ([#244](https://github.com/atinfinity/saddletag/issues/244)) ([398684f](https://github.com/atinfinity/saddletag/commit/398684f557beaf0417aa36d8588dbd0fe2367135))
* 波打った紙の四隅を、縁の端だけの 2 次式で直す ([#243](https://github.com/atinfinity/saddletag/issues/243)) ([35cfe09](https://github.com/atinfinity/saddletag/commit/35cfe09bceaf5c1d5c51fe2d9110a8cc82dee4b6))
* 複数のタグの配置から 1 つの姿勢を求める Layout を足す ([#234](https://github.com/atinfinity/saddletag/issues/234)) ([b7c8fc8](https://github.com/atinfinity/saddletag/commit/b7c8fc8709e30bbcccfcf2f8801ca10a6df9aa9e))
* 魚眼の端で細くつぶれたタグを、lens= と tilted="steep" で読む ([#242](https://github.com/atinfinity/saddletag/issues/242)) ([daa5195](https://github.com/atinfinity/saddletag/commit/daa51959a70351b454d74875320146bb60fe3d5f))


### Performance Improvements

* 直線ブレのある画像の検出を速くする ([#235](https://github.com/atinfinity/saddletag/issues/235)) ([3a9a209](https://github.com/atinfinity/saddletag/commit/3a9a20932389f669cc55f5cc93e19882930335e1))

## [0.7.0](https://github.com/atinfinity/saddletag/compare/v0.6.0...v0.7.0) (2026-12-26)


### Features

* 何も見つからなかったフレームだけ、強いブレ・逆光・小さいタグを既定で見直す ([#213](https://github.com/atinfinity/saddletag/issues/213)) ([6bc4380](https://github.com/atinfinity/saddletag/commit/6bc4380fd9191f9fd9e2baa7ec93bff1e7c2d391))
* 動いているタグの姿勢のゆがみを Tracker で補正する (rolling_shutter) ([#226](https://github.com/atinfinity/saddletag/issues/226)) ([893d5fa](https://github.com/atinfinity/saddletag/commit/893d5faa2f5b739bc7b572fcf3ba1c3fd319202b))
* 強い逆光で暗く写ったタグを、最後の見直しで読む ([#221](https://github.com/atinfinity/saddletag/issues/221)) ([7d628e6](https://github.com/atinfinity/saddletag/commit/7d628e66eb5ee43443ba25783113b3f6375069df))
* 曲がった紙のタグを読み直し、四隅を縁から測る ([#220](https://github.com/atinfinity/saddletag/issues/220)) ([8b05c2a](https://github.com/atinfinity/saddletag/commit/8b05c2a0948f2b0b3d7b4aa88dd384738d22b97e))
* 枠の一部が隠れたタグを、何も見つからなかったフレームだけ既定で立て直して読む ([#218](https://github.com/atinfinity/saddletag/issues/218)) ([1512268](https://github.com/atinfinity/saddletag/commit/151226849f5c7d6872cab5ca2a43409b2104fbbe))


### Bug Fixes

* far_tags で、傾いて枠が細くなったタグの輪郭を残す ([#211](https://github.com/atinfinity/saddletag/issues/211)) ([d9a7a9a](https://github.com/atinfinity/saddletag/commit/d9a7a9af1071d11aaadf4d0e6a5fdf91d50461de))
* 小さく傾いたタグで pose() が向きを選び間違えるのを減らす ([#219](https://github.com/atinfinity/saddletag/issues/219)) ([32eac40](https://github.com/atinfinity/saddletag/commit/32eac40238847676927e9c59bcab477e13ec4da0))
* 鏡に映ったタグや裏から見たタグを、別の ID として読むのを直す ([#208](https://github.com/atinfinity/saddletag/issues/208)) ([9b93573](https://github.com/atinfinity/saddletag/commit/9b93573f9b98575b871a7f7b28f6e15af1c6aec8))


### Performance Improvements

* 必ず不採用になる計算を先にやめて、結果を変えずに detect を速くする ([#225](https://github.com/atinfinity/saddletag/issues/225)) ([3ccc7f3](https://github.com/atinfinity/saddletag/commit/3ccc7f3e14ba53ed000f4dad8f660407ecaca4a2))

## [0.6.0](https://github.com/atinfinity/saddletag/compare/v0.5.0...v0.6.0) (2026-12-25)


### Features

* 雑然とした背景の遠い小さいタグを、元の解像度で四角形を探して読む（far_tags、Tracker は既定） ([#202](https://github.com/atinfinity/saddletag/issues/202)) ([8107917](https://github.com/atinfinity/saddletag/commit/8107917ec0f1dc2803f05c8acd28b5068dfd2ce2))


### Performance Improvements

* far_tags=True を、結果を変えずに 15〜49% 速くする ([#205](https://github.com/atinfinity/saddletag/issues/205)) ([fdb0d4e](https://github.com/atinfinity/saddletag/commit/fdb0d4e8c1d7f6637a631002984d5fb52e8a406c))

## [0.5.0](https://github.com/atinfinity/saddletag/compare/v0.4.0...v0.5.0) (2026-12-24)


### Features

* 近いタグと一緒に写った、遠くの小さいタグを拾う（detect の far_tags、Tracker は既定） ([#197](https://github.com/atinfinity/saddletag/issues/197)) ([bdb9eab](https://github.com/atinfinity/saddletag/commit/bdb9eab39c4726871bcb121d6d78e52ffd9933f6))
* 雑然とした背景の遠い小さいタグを、小さい輪郭の見直しで拾う（far_tags、Tracker は既定） ([#200](https://github.com/atinfinity/saddletag/issues/200)) ([b9502ab](https://github.com/atinfinity/saddletag/commit/b9502abe30983fa38b534f658dc8b0033e506983))

## [0.4.0](https://github.com/atinfinity/saddletag/compare/v0.3.0...v0.4.0) (2026-12-23)


### Features

* Tracker が見失ったとき、予測した四隅の位置をそのまま読む ([#177](https://github.com/atinfinity/saddletag/issues/177)) ([2647dcd](https://github.com/atinfinity/saddletag/commit/2647dcd9ea2ab7642a925914f2f26e2349f879ed))
* Tracker が見失ったとき、切り出しの中だけ遮蔽に強い読み直しを既定で行う ([#174](https://github.com/atinfinity/saddletag/issues/174)) ([de093ea](https://github.com/atinfinity/saddletag/commit/de093ea87aeb299973a662c4771f7f0a12ab2737))


### Bug Fixes

* 強いブレで、正しい合わせ込みを捨てて四隅がずれるのを直す ([#179](https://github.com/atinfinity/saddletag/issues/179)) ([b2f0e7a](https://github.com/atinfinity/saddletag/commit/b2f0e7a14e4b1503ab82a273c5ac237519d73602))
* 曲がった紙で、Tracker.pose() の投票が正しい姿勢を戻してしまうのを減らす ([#194](https://github.com/atinfinity/saddletag/issues/194)) ([6f0c333](https://github.com/atinfinity/saddletag/commit/6f0c333956bd6ff2bcb9a3f67aaa0eadfc2ac0f3))
* 曲がった紙で、姿勢の 2 つの候補を取り違えて大きく外れるのを減らす ([#192](https://github.com/atinfinity/saddletag/issues/192)) ([97524b2](https://github.com/atinfinity/saddletag/commit/97524b2bea7ffdd19a26a0084eb12eca31e06191))


### Performance Improvements

* 精密化の前の縮小を積分画像の面積平均にして速くする ([#172](https://github.com/atinfinity/saddletag/issues/172)) ([35eeb96](https://github.com/atinfinity/saddletag/commit/35eeb961d97d65c3566f57c835d85017db999eb1))

## [0.3.0](https://github.com/atinfinity/saddletag/compare/v0.2.0...v0.3.0) (2026-12-22)


### Features

* 逆光のタグを detect(backlight=True) で読めるようにする ([#167](https://github.com/atinfinity/saddletag/issues/167)) ([9ebcf70](https://github.com/atinfinity/saddletag/commit/9ebcf701182cefc07376d77b9aadd72cfa8a9fa2))


### Performance Improvements

* Tracker の切り出しを整数倍率で縮めて速くする ([#163](https://github.com/atinfinity/saddletag/issues/163)) ([b9f58cb](https://github.com/atinfinity/saddletag/commit/b9f58cb66e821cf4e9c7d8774fa400ff34252a9b))

## [0.2.0](https://github.com/atinfinity/saddletag/compare/v0.1.1...v0.2.0) (2026-12-22)


### Features

* detect(tilted=True) で傾いたタグの候補を模様の濃さから見直す ([#124](https://github.com/atinfinity/saddletag/issues/124)) ([bb21102](https://github.com/atinfinity/saddletag/commit/bb21102fd58372a77640d3aec5a044f2bf09aa12))
* detect(tilted=True) で大きく傾いたタグを見直す ([#120](https://github.com/atinfinity/saddletag/issues/120)) ([c2e7a45](https://github.com/atinfinity/saddletag/commit/c2e7a459f278aa484634e7c67478ed42c541e347))
* occluded=True で、残った 3 辺から枠を組み直して辺の遮蔽を拾う ([#149](https://github.com/atinfinity/saddletag/issues/149)) ([cd34cc6](https://github.com/atinfinity/saddletag/commit/cd34cc61414f654ce5c070f109b19b7ae2bd919d))
* strong_blur=True で、強い直線ブレのタグを拾う ([#153](https://github.com/atinfinity/saddletag/issues/153)) ([eb15a58](https://github.com/atinfinity/saddletag/commit/eb15a5875e578670ccf391d221281485fbde446a))
* 作業画像の大きさを入力の解像度から自動で決める ([#111](https://github.com/atinfinity/saddletag/issues/111)) ([f3bc194](https://github.com/atinfinity/saddletag/commit/f3bc194f5771eb2350076fc48ebc63ad4ab5667a))
* 円盤状の強いピンぼけを、型紙の 1 位の ID で読んで拾う ([#155](https://github.com/atinfinity/saddletag/issues/155)) ([9d97544](https://github.com/atinfinity/saddletag/commit/9d97544c7c6f45dc9bd92001e3966711a8afbabb))
* 検出が 1 つもないフレームだけ、大きな傾きの見直しを既定で走らせる ([#150](https://github.com/atinfinity/saddletag/issues/150)) ([bcdc921](https://github.com/atinfinity/saddletag/commit/bcdc92188ec561e7e9e88a3ac03fc933fd3e721e))


### Bug Fixes

* open the camera at the calibrated size in fieldtest capture ([#106](https://github.com/atinfinity/saddletag/issues/106)) ([8784e48](https://github.com/atinfinity/saddletag/commit/8784e487835c5bd0762416eef37bf3ee41e673e6))
* shorten the fieldtest sheet note so it fits narrow pages ([#105](https://github.com/atinfinity/saddletag/issues/105)) ([38a5851](https://github.com/atinfinity/saddletag/commit/38a5851a4509c75669cf8e9ed8cc14f0be42b995))
* 円盤状のピンぼけで別の ID を返さないようにする ([#115](https://github.com/atinfinity/saddletag/issues/115)) ([6407b7f](https://github.com/atinfinity/saddletag/commit/6407b7f950b708638dcc2ea3066f4935a93183a2))
* 小さいタグの見直しで、訂正 2 ビットの読みは score 0.92 以上だけ残す ([#135](https://github.com/atinfinity/saddletag/issues/135)) ([f2a936b](https://github.com/atinfinity/saddletag/commit/f2a936bc2fe3eb62fa7b6bda829feb32028c86bb))
* 枠の検査に落ちても ID の読み取りが確かな候補は残す ([#127](https://github.com/atinfinity/saddletag/issues/127)) ([ab6a27f](https://github.com/atinfinity/saddletag/commit/ab6a27fa5c1278286729d32b30fd65e118df6c7d))
* 自己交差した四角と平らなモデルで別の ID を返さないようにする ([#119](https://github.com/atinfinity/saddletag/issues/119)) ([63186d3](https://github.com/atinfinity/saddletag/commit/63186d39686a03df12a6556caad1bfbcef91865d))


### Performance Improvements

* occluded=True で、組み直しに回す輪郭と候補を安い検査で先に落とす ([#152](https://github.com/atinfinity/saddletag/issues/152)) ([eed70fc](https://github.com/atinfinity/saddletag/commit/eed70fccabf12d78a474f4091853a3cc7e67b2f0))
* occluded=True の 3 辺からの組み直しを、結果を変えずに速くする ([#151](https://github.com/atinfinity/saddletag/issues/151)) ([f4ca214](https://github.com/atinfinity/saddletag/commit/f4ca214648ccc83195cb21fe88905a9fb166c71e))
* tilted の模様の見直しを塊の外接矩形で切り出す ([#131](https://github.com/atinfinity/saddletag/issues/131)) ([4e6b794](https://github.com/atinfinity/saddletag/commit/4e6b7947c9d395e54cc01252c30d9ebbd7186720))
* tilted の細長い候補を、外接矩形の前に安い必要条件で落とす ([#138](https://github.com/atinfinity/saddletag/issues/138)) ([e50323b](https://github.com/atinfinity/saddletag/commit/e50323b2cf07c53ec296c0ad013bc0292816a1ab))
* tilted=True の細かい模様の見直しの拡大を 1.75 倍にする ([#154](https://github.com/atinfinity/saddletag/issues/154)) ([23e0c67](https://github.com/atinfinity/saddletag/commit/23e0c67e975531761a5441198e95375a4a66b2b4))
* ブレの当てはめを filter2D 1 回にする ([#129](https://github.com/atinfinity/saddletag/issues/129)) ([34aa1ff](https://github.com/atinfinity/saddletag/commit/34aa1ff2a2809ac0ebe670846c6456b96a6c48c3))
* 小さいタグの見直しに入る候補を白黒の変わり目で絞る ([#130](https://github.com/atinfinity/saddletag/issues/130)) ([c0be1bd](https://github.com/atinfinity/saddletag/commit/c0be1bd65c32eb27fb3813cfcf3a2ddad841cecf))
* 直線ブレの合わせ込みで、線のブレを作り直す回数を減らす ([#140](https://github.com/atinfinity/saddletag/issues/140)) ([8988229](https://github.com/atinfinity/saddletag/commit/8988229f07ef52e625efc7d103865595e1278d3d))


### Documentation

* README の最初の図を難しい条件での検出例にする ([#139](https://github.com/atinfinity/saddletag/issues/139)) ([9d68e6a](https://github.com/atinfinity/saddletag/commit/9d68e6a2115e9ba1668d10eb115e7b68ef19285e))
* トップページのタブのタイトルを SaddleTag だけにする ([#104](https://github.com/atinfinity/saddletag/issues/104)) ([bd5f794](https://github.com/atinfinity/saddletag/commit/bd5f794926c5009fa379342d079c7bd7947ff340))
* プロジェクトページのタイトルを SaddleTag にする ([#102](https://github.com/atinfinity/saddletag/issues/102)) ([0b85050](https://github.com/atinfinity/saddletag/commit/0b8505070395e58ee645245f00580903d4e4744b))
* 円盤状のピンぼけと画面表示の検出例の図を追加 ([#117](https://github.com/atinfinity/saddletag/issues/117)) ([9745926](https://github.com/atinfinity/saddletag/commit/9745926a5a59a1b7606eae9b96df53a472df613d))
* 最初の検出の別の ID は score では分けられないことを書く ([#147](https://github.com/atinfinity/saddletag/issues/147)) ([4a39e5f](https://github.com/atinfinity/saddletag/commit/4a39e5f3b3d18b973aaaea0eebd9b0589c583031))
* 古い結果ファイルを今の main で取り直し、文書の数字をそろえる ([#126](https://github.com/atinfinity/saddletag/issues/126)) ([1d2b13c](https://github.com/atinfinity/saddletag/commit/1d2b13c83afe03f884c86d07dbbf40d868562dcd))
* 実機の撮影で気をつけることを手順書に足す ([#110](https://github.com/atinfinity/saddletag/issues/110)) ([d5cbd0f](https://github.com/atinfinity/saddletag/commit/d5cbd0f640d3b4c09cd1993e96d8655435c3ff77))
* 既存のマーカーとの違いをトップページと README に書く ([#134](https://github.com/atinfinity/saddletag/issues/134)) ([5a021f6](https://github.com/atinfinity/saddletag/commit/5a021f6cca0ab96ae0511bb8b2e625614157051b))
* 既知の弱点で検出が落ちる段を数える ([#122](https://github.com/atinfinity/saddletag/issues/122)) ([d156dfd](https://github.com/atinfinity/saddletag/commit/d156dfd1e43f3fd8f282333cf27a403038b6bc2c))
* 照明のちらつきの対処を直し、横縞とピンぼけの注意を足す ([#112](https://github.com/atinfinity/saddletag/issues/112)) ([c624cf1](https://github.com/atinfinity/saddletag/commit/c624cf1a7a130aa11bf668e41d9f77eda3bc0fd5))
* 画面に出したタグの大きな傾きと映り込みを既知の弱点に書く ([#116](https://github.com/atinfinity/saddletag/issues/116)) ([1d5a98c](https://github.com/atinfinity/saddletag/commit/1d5a98ca6b39e022a64b5d2e3962ddb00e3e0ee5))
* 評価の結果を最新のコードで取り直す ([#133](https://github.com/atinfinity/saddletag/issues/133)) ([08082f1](https://github.com/atinfinity/saddletag/commit/08082f1a395af4977cb63c50f480eae880c2895f))
* 難しい条件での検出例に傾き 75° の例を足す ([#121](https://github.com/atinfinity/saddletag/issues/121)) ([0deab8b](https://github.com/atinfinity/saddletag/commit/0deab8b0e4dc106954d3d62870dacca2e5bf11f0))
* 難しい条件の例に、円盤状のピンぼけ・辺の遮蔽・強い直線ブレを足す ([#156](https://github.com/atinfinity/saddletag/issues/156)) ([b14daf6](https://github.com/atinfinity/saddletag/commit/b14daf6ea470ded5a5024b1d87830eb4379ff445))

## [0.1.1](https://github.com/atinfinity/saddletag/compare/v0.1.0...v0.1.1) (2026-12-20)


### Bug Fixes

* 校正ツールのプレビューを軽くし、エラーをわかるメッセージにする ([#101](https://github.com/atinfinity/saddletag/issues/101)) ([e62f032](https://github.com/atinfinity/saddletag/commit/e62f032800787066116e18c509659370889385eb))


### Documentation

* PyPI 公開済みに合わせてインストールの説明を直す ([#96](https://github.com/atinfinity/saddletag/issues/96)) ([a22782d](https://github.com/atinfinity/saddletag/commit/a22782d069388bb798cbc3fdcacdf954a9257a46))
* README に対応プラットフォームを書く ([#98](https://github.com/atinfinity/saddletag/issues/98)) ([26abd9a](https://github.com/atinfinity/saddletag/commit/26abd9a3a481a12603fa42c297412823599b2a4a))
* 著作権者の表示と NOTICE を足す ([#99](https://github.com/atinfinity/saddletag/issues/99)) ([9cc4255](https://github.com/atinfinity/saddletag/commit/9cc42550712495d56d153bc9bf1defd891ecbf83))

## 0.1.0 (2026-12-19)


### Documentation

* サイトのメニューで節とページを見分けやすくし、補正のコード例を alpha=1 にする ([#87](https://github.com/atinfinity/saddletag/issues/87)) ([643ea3f](https://github.com/atinfinity/saddletag/commit/643ea3ff45af3316152fb702256de1f6fbc20929))
* 説明図の追加と、補正済み画像を前提にした使い方 ([#85](https://github.com/atinfinity/saddletag/issues/85)) ([d009f02](https://github.com/atinfinity/saddletag/commit/d009f02a2f39f581c31b7ac8e4d97ec6ea04a946))
